package com.longyu.translator.engine

import android.content.Context
import com.longyu.translator.nativebridge.LlamaNativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * 封装原生 llama.cpp Android 推理引擎：
 * - 自动探测 Vulkan GPU 设备列表与显存
 * - 优先使用 Vulkan GPU 加速，加载失败或推理中途崩溃自动无感回退 ARM CPU
 * - 支持实时流式回调与随时取消
 */
class LocalModelEngine(private val appContext: Context) {

    data class GpuDevice(
        val id: String,
        val backend: String,
        val name: String,
        val type: String,
        val totalMiB: Long,
        val freeMiB: Long,
        val isSoftware: Boolean
    )

    data class ProbeSummary(
        val backends: List<String>,
        val devices: List<GpuDevice>,
        val preferredDevice: GpuDevice?,
        val hasVulkanGpu: Boolean
    )

    data class LoadResult(
        val ok: Boolean,
        val acceleration: String,
        val deviceId: String,
        val deviceName: String,
        val fallback: Boolean,
        val fallbackReason: String,
        val error: String
    )

    data class GenerationResult(
        val ok: Boolean,
        val text: String,
        val acceleration: String,
        val deviceName: String,
        val durationMs: Long,
        val promptTps: Double,
        val genTps: Double,
        val cancelled: Boolean,
        val fallbackNotice: String,
        val error: String
    )

    private val mutex = Mutex()

    @Volatile
    private var initialized = false

    @Volatile
    private var loadedBackends: List<String> = emptyList()

    @Volatile
    private var gpuBrokenForSession = false

    @Volatile
    var isModelLoaded: Boolean = false
        private set

    @Volatile
    var currentAcceleration: String = "cpu"
        private set

    @Volatile
    var currentDeviceName: String = "CPU"
        private set

    private val crashGuardPrefs by lazy {
        appContext.getSharedPreferences("longyu_crash_guard", Context.MODE_PRIVATE)
    }

    /** 检查上次是否在 Vulkan GPU 原生加载/推理中发生进程闪退（或 LMKD 强杀），若是则清除标记并返回 true。 */
    fun consumePendingGpuCrashFlag(): Boolean {
        val crashed = crashGuardPrefs.getBoolean("gpu_inflight", false)
        if (crashed) {
            crashGuardPrefs.edit().putBoolean("gpu_inflight", false).commit()
        }
        return crashed
    }

    private fun setGpuInflight(inFlight: Boolean) {
        crashGuardPrefs.edit().putBoolean("gpu_inflight", inFlight).commit()
    }

    suspend fun probeDevices(): ProbeSummary = withContext(Dispatchers.IO) {
        mutex.withLock {
            ensureInitializedLocked()
            val raw = LlamaNativeBridge.nativeProbeDevices()
            val arr = runCatching { JSONArray(raw) }.getOrDefault(JSONArray())
            val devices = mutableListOf<GpuDevice>()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                devices.add(
                    GpuDevice(
                        id = obj.optString("id"),
                        backend = obj.optString("backend", "vulkan"),
                        name = obj.optString("name"),
                        type = obj.optString("type", "gpu"),
                        totalMiB = obj.optLong("totalMiB", 0L),
                        freeMiB = obj.optLong("freeMiB", 0L),
                        isSoftware = obj.optBoolean("isSoftware", false)
                    )
                )
            }
            val usable = devices.filter { !it.isSoftware }
            val preferred = usable.firstOrNull()
            ProbeSummary(
                backends = loadedBackends,
                devices = devices,
                preferredDevice = preferred,
                hasVulkanGpu = preferred != null && !gpuBrokenForSession
            )
        }
    }

    suspend fun translate(
        modelPath: String,
        plan: LongyuDirectionEngine.PromptPlan,
        preferGpu: Boolean,
        preferredDeviceId: String = "",
        temperature: Float = 0.25f,
        seed: Int = -1,
        presencePenalty: Float = 0.0f,
        onStreamUpdate: (String) -> Unit
    ): GenerationResult = withContext(Dispatchers.IO) {
        mutex.withLock {
            ensureInitializedLocked()

            val nCtx = if (plan.userPrompt.length > 1100) 4096 else 2048
            val tryGpu = preferGpu && !gpuBrokenForSession
            if (tryGpu) setGpuInflight(true)
            val loadRes = try {
                parseLoadResult(
                    LlamaNativeBridge.nativeLoadModel(modelPath, tryGpu, preferredDeviceId, nCtx)
                )
            } finally {
                if (tryGpu) setGpuInflight(false)
            }
            if (!loadRes.ok) {
                isModelLoaded = false
                return@withContext GenerationResult(
                    ok = false, text = "", acceleration = "cpu", deviceName = "CPU",
                    durationMs = 0, promptTps = 0.0, genTps = 0.0, cancelled = false,
                    fallbackNotice = "", error = loadRes.error.ifBlank { "模型加载失败" }
                )
            }

            isModelLoaded = true
            if (loadRes.fallback) {
                gpuBrokenForSession = true
            }
            currentAcceleration = loadRes.acceleration
            currentDeviceName = loadRes.deviceName

            var fallbackNotice = loadRes.fallbackReason
            val runningOnGpu = currentAcceleration == "gpu"
            if (runningOnGpu) setGpuInflight(true)
            var genObj = try {
                runNativeGenerate(plan, temperature, seed, presencePenalty, onStreamUpdate)
            } finally {
                if (runningOnGpu) setGpuInflight(false)
            }

            // 若 GPU 推理中途出现 decode 错误，自动降级为纯 CPU 重载并重试当前翻译一次
            if (!genObj.optBoolean("ok", false) &&
                genObj.optBoolean("decodeError", false) &&
                !genObj.optBoolean("cancelled", false) &&
                currentAcceleration == "gpu"
            ) {
                gpuBrokenForSession = true
                onStreamUpdate("")
                val cpuLoad = parseLoadResult(
                    LlamaNativeBridge.nativeLoadModel(modelPath, false, "", nCtx)
                )
                if (cpuLoad.ok) {
                    currentAcceleration = "cpu"
                    currentDeviceName = "CPU"
                    fallbackNotice = "Vulkan 推理异常，已自动回退 CPU 完成"
                    genObj = runNativeGenerate(plan, temperature, seed, presencePenalty, onStreamUpdate)
                }
            }

            val cancelled = genObj.optBoolean("cancelled", false)
            if (!genObj.optBoolean("ok", false)) {
                return@withContext GenerationResult(
                    ok = false,
                    text = "",
                    acceleration = currentAcceleration,
                    deviceName = currentDeviceName,
                    durationMs = 0,
                    promptTps = 0.0,
                    genTps = 0.0,
                    cancelled = cancelled,
                    fallbackNotice = fallbackNotice,
                    error = genObj.optString("error", if (cancelled) "已取消翻译" else "推理失败")
                )
            }

            val cleaned = LongyuDirectionEngine.stripThinking(genObj.optString("text", ""))
            GenerationResult(
                ok = true,
                text = cleaned,
                acceleration = genObj.optString("acceleration", currentAcceleration),
                deviceName = genObj.optString("deviceName", currentDeviceName),
                durationMs = genObj.optLong("durationMs", 0L),
                promptTps = genObj.optDouble("promptTps", 0.0),
                genTps = genObj.optDouble("genTps", 0.0),
                cancelled = false,
                fallbackNotice = fallbackNotice,
                error = ""
            )
        }
    }

    private fun runNativeGenerate(
        plan: LongyuDirectionEngine.PromptPlan,
        temperature: Float,
        seed: Int,
        presencePenalty: Float,
        onStreamUpdate: (String) -> Unit
    ): JSONObject {
        val rawBuffer = StringBuilder()
        var lastEmitNs = 0L
        var lastEmittedLen = 0
        val throttleNs = 40_000_000L // ~25fps 节流合并，避免每 token 触发布局重排
        val cb = object : LlamaNativeBridge.TokenCallback {
            override fun onToken(piece: String) {
                rawBuffer.append(piece)
                val now = System.nanoTime()
                if (lastEmittedLen > 0 && now - lastEmitNs < throttleNs) {
                    return
                }
                val raw = rawBuffer.toString()
                val visible = if (raw.indexOf('<') >= 0) {
                    LongyuDirectionEngine.stripThinking(raw)
                } else {
                    raw.trimStart()
                }
                if (visible.isNotEmpty() && visible.length != lastEmittedLen) {
                    lastEmitNs = now
                    lastEmittedLen = visible.length
                    onStreamUpdate(visible)
                }
            }
        }
        val rawJson = LlamaNativeBridge.nativeGenerate(
            plan.systemPrompt,
            plan.userPrompt,
            plan.recommendedMaxTokens,
            temperature,
            seed,
            presencePenalty,
            cb
        )
        return runCatching { JSONObject(rawJson) }.getOrElse {
            JSONObject().put("ok", false).put("error", "解析推理结果失败")
        }
    }

    fun cancel() {
        if (initialized) {
            LlamaNativeBridge.nativeCancel()
        }
    }

    suspend fun unload() = withContext(Dispatchers.IO) {
        cancel()
        mutex.withLock {
            if (initialized) {
                LlamaNativeBridge.nativeUnload()
            }
            isModelLoaded = false
            gpuBrokenForSession = false
        }
    }

    private fun ensureInitializedLocked() {
        if (!initialized) {
            LlamaNativeBridge.ensureLoaded()
            val libDir = appContext.applicationInfo.nativeLibraryDir ?: ""
            val raw = LlamaNativeBridge.nativeInit(libDir)
            loadedBackends = raw.split(",").map { it.trim() }.filter { it.isNotEmpty() }
            initialized = true
        }
    }

    private fun parseLoadResult(raw: String): LoadResult {
        val obj = runCatching { JSONObject(raw) }.getOrNull()
            ?: return LoadResult(false, "cpu", "", "CPU", false, "", "返回数据异常")
        return LoadResult(
            ok = obj.optBoolean("ok", false),
            acceleration = obj.optString("acceleration", "cpu"),
            deviceId = obj.optString("device", ""),
            deviceName = obj.optString("deviceName", "CPU"),
            fallback = obj.optBoolean("fallback", false),
            fallbackReason = obj.optString("fallbackReason", ""),
            error = obj.optString("error", "")
        )
    }
}
