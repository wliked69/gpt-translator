package com.longyu.translator

import android.app.ActivityManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.ContextCompat
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.longyu.translator.databinding.ActivityMainBinding
import com.longyu.translator.databinding.BottomSheetModelBinding
import com.longyu.translator.engine.LocalModelEngine
import com.longyu.translator.engine.LongyuDirectionEngine
import com.longyu.translator.engine.LongyuDirectionEngine.Direction
import com.longyu.translator.engine.LongyuDirectionEngine.Intensity
import com.longyu.translator.model.ModelManager
import kotlin.random.Random
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var modelManager: ModelManager
    private lateinit var modelEngine: LocalModelEngine

    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private val prefs by lazy { getSharedPreferences("longyu_prefs", Context.MODE_PRIVATE) }

    private var selectedDirection: Direction = Direction.AUTO
    private var selectedIntensity: Intensity = Intensity.STANDARD
    private var localModels: List<ModelManager.LocalModelFile> = emptyList()
    private var activeModel: ModelManager.LocalModelFile? = null
    private var probeSummary: LocalModelEngine.ProbeSummary? = null

    private var lastTranslatedText: String = ""
    private var lastResolvedDirection: Direction? = null
    private var pendingAutoTranslate: Boolean = false

    private var translateJob: Job? = null
    private var elapsedJob: Job? = null
    private var downloadJob: Job? = null
    private var backgroundUnloadJob: Job? = null

    private var modelSheet: BottomSheetDialog? = null
    private var sheetBinding: BottomSheetModelBinding? = null

    private var autoPromptShown = false

    private val importLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            startImportFromUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        applySavedNightMode()
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        modelManager = ModelManager(applicationContext)
        modelEngine = LocalModelEngine(applicationContext)
        selectedIntensity = Intensity.fromId(prefs.getString("intensity_id", Intensity.STANDARD.id))

        setupViews()
        refreshThemeButtonLabel()
        updateDirectionButtons()
        updateIntensityButtons()
        if (modelEngine.consumePendingGpuCrashFlag() && preferGpu()) {
            prefs.edit().putBoolean("prefer_gpu", false).apply()
            showNotice("上次 Vulkan 加速异常退出，已自动切回稳定 CPU 模式（可在设置中重新开启）", error = true)
        }
        handleIncomingIntent(intent)
        refreshEnvironment(autoPromptIfMissing = true)
    }

    override fun onResume() {
        super.onResume()
        backgroundUnloadJob?.cancel()
        backgroundUnloadJob = null
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (translateJob?.isActive == true || !modelEngine.isModelLoaded) return
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level == android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE
        ) {
            backgroundUnloadJob?.cancel()
            uiScope.launch {
                modelEngine.unload()
                refreshBottomSheetUi()
            }
        } else if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            backgroundUnloadJob?.cancel()
            backgroundUnloadJob = uiScope.launch {
                delay(45_000L)
                if (translateJob?.isActive != true && modelEngine.isModelLoaded) {
                    modelEngine.unload()
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    override fun onDestroy() {
        downloadJob?.cancel()
        translateJob?.cancel()
        elapsedJob?.cancel()
        modelEngine.cancel()
        if (isFinishing) {
            CoroutineScope(Dispatchers.IO).launch { modelEngine.unload() }
        }
        uiScope.cancel()
        super.onDestroy()
    }

    private fun applySavedNightMode() {
        val night = prefs.getBoolean("night_mode", false)
        AppCompatDelegate.setDefaultNightMode(
            if (night) AppCompatDelegate.MODE_NIGHT_YES else AppCompatDelegate.MODE_NIGHT_NO
        )
    }

    private fun preferGpu(): Boolean = prefs.getBoolean("prefer_gpu", true)

    private fun selectedMirrorIndex(): Int =
        prefs.getInt("mirror_index", 0).coerceIn(0, ModelManager.MIRROR_OPTIONS.lastIndex)

    private fun selectedMirrorPrefix(): String = ModelManager.MIRROR_OPTIONS[selectedMirrorIndex()].second

    private fun setupViews() {
        binding.btnTheme.setOnClickListener {
            val nextNight = !prefs.getBoolean("night_mode", false)
            prefs.edit().putBoolean("night_mode", nextNight).apply()
            AppCompatDelegate.setDefaultNightMode(
                if (nextNight) AppCompatDelegate.MODE_NIGHT_YES else AppCompatDelegate.MODE_NIGHT_NO
            )
        }

        binding.btnEnginePill.setOnClickListener { openModelSettingsSheet() }

        binding.btnDirAuto.setOnClickListener { setDirection(Direction.AUTO) }
        binding.btnDirPlain.setOnClickListener { setDirection(Direction.TO_PLAIN) }
        binding.btnDirDragon.setOnClickListener { setDirection(Direction.TO_DRAGON) }

        binding.btnIntGentle.setOnClickListener { setIntensity(Intensity.GENTLE) }
        binding.btnIntStandard.setOnClickListener { setIntensity(Intensity.STANDARD) }
        binding.btnIntRuthless.setOnClickListener { setIntensity(Intensity.RUTHLESS) }

        binding.btnSwap.setOnClickListener { swapAndRetranslate() }
        binding.btnTranslate.setOnClickListener { startTranslation(rephrase = false) }
        binding.btnRephrase.setOnClickListener { rephraseCurrent() }
        binding.btnCancel.setOnClickListener { cancelTranslation() }

        binding.btnPaste.setOnClickListener { pasteFromClipboard() }
        binding.btnClear.setOnClickListener {
            binding.etSource.setText("")
            clearOutput()
        }
        binding.btnCopy.setOnClickListener { copyOutputToClipboard() }

        binding.btnBannerMirror.setOnClickListener { showMirrorPickerDialog() }
        binding.btnBannerDownload.setOnClickListener { confirmAndDownloadFromGitHub() }
        binding.btnBannerImport.setOnClickListener { launchFilePicker() }
        binding.btnBannerCancelDownload.setOnClickListener { cancelModelTransfer() }

        binding.etSource.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                val text = s?.toString().orEmpty()
                val chars = LongyuDirectionEngine.countNonSpaceChars(text)
                binding.tvCharCount.text = "$chars 字"
                if (translateJob?.isActive == true) {
                    cancelTranslation(silent = true)
                }
            }
        })
    }

    private fun refreshThemeButtonLabel() {
        val isNight = prefs.getBoolean("night_mode", false)
        binding.btnTheme.text = if (isNight) "日间" else "夜间"
    }

    private fun setDirection(dir: Direction) {
        if (selectedDirection != dir) {
            selectedDirection = dir
            updateDirectionButtons()
        }
    }

    private fun setIntensity(level: Intensity) {
        if (selectedIntensity != level) {
            selectedIntensity = level
            prefs.edit().putString("intensity_id", level.id).apply()
            updateIntensityButtons()
            showNotice("已切换浓度：${level.label}", error = false)
        }
    }

    private fun updateIntensityButtons() {
        val mapping = listOf(
            binding.btnIntGentle to Intensity.GENTLE,
            binding.btnIntStandard to Intensity.STANDARD,
            binding.btnIntRuthless to Intensity.RUTHLESS
        )
        for ((view, level) in mapping) {
            val active = level == selectedIntensity
            view.setBackgroundResource(if (active) R.drawable.bg_btn_primary else R.drawable.bg_btn_soft)
            view.setTextColor(
                ContextCompat.getColor(
                    this,
                    if (active) R.color.longyu_on_accent else R.color.longyu_ink
                )
            )
        }
    }

    private fun handleIncomingIntent(incoming: Intent?) {
        if (incoming == null) return
        val extracted = when (incoming.action) {
            Intent.ACTION_PROCESS_TEXT -> incoming.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()
            Intent.ACTION_SEND -> if (incoming.type == "text/plain") incoming.getStringExtra(Intent.EXTRA_TEXT) else null
            else -> null
        }?.trim()
        if (extracted.isNullOrEmpty()) return

        binding.etSource.setText(extracted)
        binding.etSource.setSelection(extracted.length)
        clearOutput()
        showNotice("已接收系统划词/分享文本", error = false)
        if (activeModel != null) {
            startTranslation(rephrase = false)
        } else {
            pendingAutoTranslate = true
        }
    }

    private data class DeviceRamInfo(val totalGb: Double, val availGb: Double)

    private fun readDeviceRamInfo(): DeviceRamInfo? {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return null
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val gb = 1024.0 * 1024.0 * 1024.0
        return DeviceRamInfo(memInfo.totalMem / gb, memInfo.availMem / gb)
    }

    private fun isHeavyModel(nameOrId: String, sizeBytes: Long = 0L): Boolean {
        val lowered = nameOrId.lowercase()
        return sizeBytes >= 4_500_000_000L || lowered.contains("9b")
    }

    private fun guardHeavyModelRam(
        label: String,
        sizeBytes: Long,
        onProceed: () -> Unit
    ) {
        val ram = readDeviceRamInfo()
        // 8GB 手机 Android 通常报告 7.2~7.8 GB；12GB 手机通常 >= 10.6 GB
        if (isHeavyModel(label, sizeBytes) && ram != null && ram.totalGb < 9.5) {
            AlertDialog.Builder(this)
                .setTitle("内存不足风险提醒")
                .setMessage(
                    String.format(
                        "检测到当前设备总内存约 %.1f GB（当前可用 %.1f GB）。\n\n" +
                            "9B 旗舰版模型体积约 5.29 GB，在 10GB 以下手机上加载极易被系统回收导致闪退或极慢。\n" +
                            "强烈建议使用 4B 轻量版（2.55 GB）；如仅用于尝鲜，也可坚持继续。",
                        ram.totalGb, ram.availGb
                    )
                )
                .setPositiveButton("改用 4B / 取消", null)
                .setNegativeButton("坚持继续") { _, _ -> onProceed() }
                .show()
            return
        }
        onProceed()
    }

    private fun updateDirectionButtons() {
        val mapping = listOf(
            binding.btnDirAuto to Direction.AUTO,
            binding.btnDirPlain to Direction.TO_PLAIN,
            binding.btnDirDragon to Direction.TO_DRAGON
        )
        for ((view, dir) in mapping) {
            val active = dir == selectedDirection
            view.setBackgroundResource(if (active) R.drawable.bg_btn_primary else R.drawable.bg_btn_soft)
            view.setTextColor(
                ContextCompat.getColor(
                    this,
                    if (active) R.color.longyu_on_accent else R.color.longyu_ink
                )
            )
        }
    }

    private fun refreshEnvironment(autoPromptIfMissing: Boolean = false) {
        uiScope.launch {
            val models = withContext(Dispatchers.IO) { modelManager.scanLocalModels() }
            localModels = models
            val savedName = prefs.getString("selected_model_name", "").orEmpty()
            activeModel = models.firstOrNull { it.name == savedName } ?: models.firstOrNull()

            val probe = runCatching { modelEngine.probeDevices() }.getOrNull()
            probeSummary = probe

            updateEnginePillAndBanner()
            refreshBottomSheetUi()

            if (pendingAutoTranslate && activeModel != null) {
                pendingAutoTranslate = false
                startTranslation(rephrase = false)
            } else if (autoPromptIfMissing && activeModel == null && !autoPromptShown && downloadJob?.isActive != true) {
                autoPromptShown = true
                showMissingModelAutoDialog()
            }
        }
    }

    private fun updateEnginePillAndBanner() {
        val model = activeModel
        val probe = probeSummary
        if (model == null) {
            binding.dotEngineStatus.setBackgroundResource(R.drawable.dot_missing)
            binding.tvEnginePill.text = "待下载模型"
            binding.cardModelBanner.visibility = View.VISIBLE
            if (downloadJob?.isActive != true) {
                val mirrorLabel = ModelManager.MIRROR_OPTIONS[selectedMirrorIndex()].first
                val tier = selectedTier()
                binding.tvBannerTitle.text = "未检测到本地模型（默认 ${tier.shortName} · ${tier.sizeText}）"
                binding.tvBannerDesc.text = "当前线路：$mirrorLabel · 支持 8 线程并发分块与断点续传，点右上角胶囊可切换 4B / 9B 双向闭环版 v8。"
                binding.pbBannerDownload.visibility = View.GONE
                binding.tvBannerProgress.visibility = View.GONE
                binding.btnBannerMirror.visibility = View.VISIBLE
                binding.btnBannerDownload.visibility = View.VISIBLE
                binding.btnBannerImport.visibility = View.VISIBLE
                binding.btnBannerCancelDownload.visibility = View.GONE
            }
        } else {
            binding.dotEngineStatus.setBackgroundResource(R.drawable.dot_ready)
            val accelTag = when {
                !preferGpu() -> "CPU"
                probe?.hasVulkanGpu == true -> "GPU"
                probe != null -> "CPU"
                else -> "离线"
            }
            binding.tvEnginePill.text = "本地小模型 · $accelTag"
            if (downloadJob?.isActive != true) {
                binding.cardModelBanner.visibility = View.GONE
            }
        }
    }

    private fun selectedTierIndex(): Int {
        return prefs.getInt("download_tier_index", 0)
            .coerceIn(0, ModelManager.MODEL_PRESETS.lastIndex)
    }

    private fun selectedTier(): ModelManager.ModelPreset =
        ModelManager.MODEL_PRESETS[selectedTierIndex()]

    private fun showMissingModelAutoDialog() {
        val onWifi = isOnUnmeteredWifi()
        val netTip = if (onWifi) {
            "当前已连接 Wi-Fi，可从 GitHub（wliked69/gpt-translator）8 线程断点续传下载：\n• 4B 双向闭环轻量版 v8（2.55 GB，推荐 8GB+ 手机）\n• 9B 双向闭环旗舰版 v8（5.29 GB，建议 12GB+ 旗舰手机）"
        } else {
            "当前未检测到 Wi-Fi，建议在 Wi-Fi 下下载 4B（2.55 GB）或 9B 旗舰版 v8（5.29 GB），也可直接导入手机里的 GGUF 文件。"
        }
        AlertDialog.Builder(this)
            .setTitle("未检测到本地翻译模型")
            .setMessage(netTip)
            .setPositiveButton("下载 4B 轻量版 v8") { _, _ ->
                prefs.edit().putInt("download_tier_index", 0).apply()
                startGitHubDownload(ModelManager.MODEL_PRESETS[0])
            }
            .setNeutralButton("下载 9B 旗舰版 v8") { _, _ ->
                guardHeavyModelRam("9B", 5_681_018_528L) {
                    prefs.edit().putInt("download_tier_index", 1).apply()
                    startGitHubDownload(ModelManager.MODEL_PRESETS[1])
                }
            }
            .setNegativeButton("导入本地 / 稍后", null)
            .show()
    }

    private fun confirmAndDownloadFromGitHub(preset: ModelManager.ModelPreset = selectedTier()) {
        if (downloadJob?.isActive == true) return
        val expectedBytes = if (preset.id.contains("9b", ignoreCase = true)) 5_681_018_528L else 2_741_241_920L
        guardHeavyModelRam(preset.id, expectedBytes) {
            if (isOnUnmeteredWifi()) {
                startGitHubDownload(preset)
            } else {
                AlertDialog.Builder(this)
                    .setTitle("流量下载提示")
                    .setMessage("当前似乎在使用移动数据，${preset.shortName} 体积约 ${preset.sizeText}。确定继续从 GitHub 下载吗？（支持随时暂停和断点续传）")
                    .setPositiveButton("继续下载") { _, _ -> startGitHubDownload(preset) }
                    .setNegativeButton("取消", null)
                    .show()
            }
        }
    }

    private fun isOnUnmeteredWifi(): Boolean {
        val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return false
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
    }

    private fun startGitHubDownload(preset: ModelManager.ModelPreset = selectedTier()) {
        if (downloadJob?.isActive == true) return
        modelSheet?.dismiss()
        showTransferUi("正在连接 GitHub 获取 ${preset.shortName} 清单…")
        val mirrorPrefix = selectedMirrorPrefix()

        downloadJob = uiScope.launch {
            try {
                val installed = modelManager.downloadFromGitHub(
                    mirrorPrefix = mirrorPrefix,
                    manifestUrl = preset.manifestUrl
                ) { progress ->
                    uiScope.launch { renderTransferProgress(progress) }
                }
                prefs.edit().putString("selected_model_name", installed.name).apply()
                showNotice("模型已就绪：${installed.name}")
                refreshEnvironment(autoPromptIfMissing = false)
            } catch (_: CancellationException) {
                showNotice("已暂停下载，下次将继续断点续传", error = false)
                updateEnginePillAndBanner()
            } catch (e: Exception) {
                showNotice(e.message ?: "下载失败，请在设置中切换镜像线路后重试", error = true)
                binding.tvBannerTitle.text = "下载未完成（支持断点续传）"
                binding.tvBannerDesc.text = e.message ?: "网络异常，可点击右上角胶囊切换镜像线路后重试。"
                binding.pbBannerDownload.visibility = View.GONE
                binding.tvBannerProgress.visibility = View.GONE
                binding.btnBannerMirror.visibility = View.VISIBLE
                binding.btnBannerDownload.visibility = View.VISIBLE
                binding.btnBannerDownload.text = "继续下载"
                binding.btnBannerImport.visibility = View.VISIBLE
                binding.btnBannerCancelDownload.visibility = View.GONE
            } finally {
                downloadJob = null
            }
        }
    }

    private fun launchFilePicker() {
        importLauncher.launch(arrayOf("application/octet-stream", "*/*"))
    }

    private fun startImportFromUri(uri: android.net.Uri) {
        if (downloadJob?.isActive == true) {
            showNotice("正在下载或导入模型，请稍候", error = true)
            return
        }
        modelSheet?.dismiss()
        showTransferUi("正在导入本地 GGUF 模型…")
        downloadJob = uiScope.launch {
            try {
                val installed = modelManager.importFromUri(uri) { progress ->
                    uiScope.launch { renderTransferProgress(progress) }
                }
                prefs.edit().putString("selected_model_name", installed.name).apply()
                showNotice("已导入模型：${installed.name}")
                refreshEnvironment(autoPromptIfMissing = false)
            } catch (_: CancellationException) {
                showNotice("已取消导入", error = false)
                updateEnginePillAndBanner()
            } catch (e: Exception) {
                showNotice(e.message ?: "导入失败", error = true)
                updateEnginePillAndBanner()
            } finally {
                downloadJob = null
            }
        }
    }

    private fun cancelModelTransfer() {
        downloadJob?.cancel()
    }

    private fun showMirrorPickerDialog() {
        val labels = ModelManager.MIRROR_OPTIONS.map { it.first }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("选择 GitHub 下载线路")
            .setSingleChoiceItems(labels, selectedMirrorIndex()) { dialog, which ->
                prefs.edit().putInt("mirror_index", which).apply()
                showNotice("已切换线路：${labels[which]}")
                updateEnginePillAndBanner()
                refreshBottomSheetUi()
                dialog.dismiss()
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showTransferUi(title: String) {
        binding.cardModelBanner.visibility = View.VISIBLE
        binding.tvBannerTitle.text = title
        binding.tvBannerDesc.text = "8 线程分块并发下载中（${ModelManager.MIRROR_OPTIONS[selectedMirrorIndex()].first}），可随时暂停切换线路断点续传。"
        binding.pbBannerDownload.visibility = View.VISIBLE
        binding.pbBannerDownload.isIndeterminate = true
        binding.tvBannerProgress.visibility = View.VISIBLE
        binding.tvBannerProgress.text = "准备中…"
        binding.btnBannerMirror.visibility = View.GONE
        binding.btnBannerDownload.visibility = View.GONE
        binding.btnBannerImport.visibility = View.GONE
        binding.btnBannerCancelDownload.visibility = View.VISIBLE
    }

    private fun renderTransferProgress(p: ModelManager.DownloadProgress) {
        binding.tvBannerTitle.text = p.stage
        if (p.totalBytes > 0L) {
            binding.pbBannerDownload.isIndeterminate = false
            binding.pbBannerDownload.progress = p.percent
            val doneMb = p.downloadedBytes / (1024.0 * 1024.0)
            val totalMb = p.totalBytes / (1024.0 * 1024.0)
            val threadPart = if (p.activeThreads > 0) " · ${p.activeThreads} 线程" else ""
            val speedText = if (p.speedBytesPerSec > 0) {
                String.format(" · %.2f MB/s", p.speedBytesPerSec / (1024.0 * 1024.0))
            } else {
                ""
            }
            binding.tvBannerProgress.text = String.format(
                "%d%%（%.0f / %.0f MB）%s%s",
                p.percent, doneMb, totalMb, threadPart, speedText
            )
        } else {
            binding.pbBannerDownload.isIndeterminate = true
            binding.tvBannerProgress.text = p.stage
        }
    }

    private fun rephraseCurrent() {
        if (translateJob?.isActive == true) return
        val source = binding.etSource.text?.toString().orEmpty()
        if (source.isBlank()) {
            showNotice("请先输入或粘贴原文", error = false)
            return
        }
        showNotice("正在换一种叠甲方式重译…", error = false)
        startTranslation(rephrase = true)
    }

    private fun startTranslation(rephrase: Boolean = false) {
        if (translateJob?.isActive == true) return
        val source = binding.etSource.text?.toString().orEmpty()
        if (source.isBlank()) {
            showNotice("请先输入或粘贴原文", error = false)
            return
        }
        val model = activeModel
        if (model == null) {
            showMissingModelAutoDialog()
            return
        }

        val plan = LongyuDirectionEngine.buildPrompts(source, selectedDirection, selectedIntensity)
        setTranslatingUi(true)
        binding.tvOutput.text = ""
        binding.tvOutputStatus.text = if (rephrase) "换种表达生成中…" else "加载模型中…"

        val startMs = System.currentTimeMillis()
        elapsedJob = uiScope.launch {
            while (isActive) {
                val sec = (System.currentTimeMillis() - startMs) / 1000.0
                binding.btnTranslate.text = String.format("翻译中 %.1fs", sec)
                delay(100)
            }
        }

        val preferGpu = preferGpu()
        val devId = probeSummary?.preferredDevice?.id.orEmpty()
        val temp = if (rephrase) 0.68f else 0.25f
        val seed = if (rephrase) Random.nextInt(1, Int.MAX_VALUE) else -1
        val presencePenalty = if (rephrase) 0.25f else 0.0f

        translateJob = uiScope.launch {
            try {
                val res = modelEngine.translate(
                    modelPath = model.path,
                    plan = plan,
                    preferGpu = preferGpu,
                    preferredDeviceId = devId,
                    temperature = temp,
                    seed = seed,
                    presencePenalty = presencePenalty
                ) { partial ->
                    uiScope.launch {
                        if (translateJob?.isActive == true) {
                            binding.tvOutput.text = partial
                        }
                    }
                }
                if (res.ok) {
                    lastTranslatedText = res.text
                    lastResolvedDirection = plan.resolvedDirection
                    binding.tvOutput.text = res.text

                    val metrics = LongyuDirectionEngine.computeMetrics(source, res.text)
                    val prefix = if (selectedDirection == Direction.AUTO) "已识别：" else ""
                    val ratioPart = if (plan.resolvedDirection == Direction.TO_DRAGON) {
                        "${plan.styleLabel} · 注水 +${metrics.expansionRatio}%"
                    } else {
                        "脱水 ${metrics.compressionRatio}%"
                    }
                    val accelPart = if (res.acceleration == "gpu") "GPU" else "CPU"
                    val speedPart = if (res.genTps > 0.1) String.format(" · %.1f t/s", res.genTps) else ""
                    binding.tvOutputStatus.text =
                        "$prefix${plan.resolvedDirection.label} · $ratioPart · $accelPart$speedPart"

                    if (res.fallbackNotice.isNotBlank()) {
                        showNotice(res.fallbackNotice, error = true)
                    } else {
                        showNotice("翻译完成（${res.deviceName} · ${res.durationMs}ms）", error = false)
                    }
                    updateEnginePillAndBanner()
                } else if (!res.cancelled) {
                    showNotice(res.error.ifBlank { "翻译失败" }, error = true)
                    binding.tvOutputStatus.text = ""
                }
            } catch (_: CancellationException) {
                showNotice("已取消翻译", error = false)
            } catch (e: Exception) {
                showNotice(e.message ?: "翻译发生异常", error = true)
            } finally {
                elapsedJob?.cancel()
                elapsedJob = null
                translateJob = null
                setTranslatingUi(false)
            }
        }
    }

    private fun cancelTranslation(silent: Boolean = false) {
        modelEngine.cancel()
        translateJob?.cancel()
        elapsedJob?.cancel()
        setTranslatingUi(false)
        if (!silent) {
            showNotice("已取消翻译", error = false)
        }
    }

    private fun setTranslatingUi(busy: Boolean) {
        binding.btnTranslate.isEnabled = !busy
        binding.btnSwap.isEnabled = !busy
        binding.btnRephrase.isEnabled = !busy
        binding.btnCancel.visibility = if (busy) View.VISIBLE else View.GONE
        if (!busy) {
            binding.btnTranslate.text = "翻译"
        }
    }

    private fun swapAndRetranslate() {
        if (translateJob?.isActive == true || lastTranslatedText.isBlank()) {
            showNotice("暂无可互换的译文", error = false)
            return
        }
        val nextDir = if (lastResolvedDirection == Direction.TO_PLAIN) {
            Direction.TO_DRAGON
        } else {
            Direction.TO_PLAIN
        }
        val nextSource = lastTranslatedText
        setDirection(nextDir)
        binding.etSource.setText(nextSource)
        binding.etSource.setSelection(nextSource.length)
        showNotice("已互换方向", error = false)
        startTranslation()
    }

    private fun clearOutput() {
        lastTranslatedText = ""
        lastResolvedDirection = null
        binding.tvOutput.text = ""
        binding.tvOutputStatus.text = ""
    }

    private fun pasteFromClipboard() {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        val text = cm.primaryClip?.getItemAt(0)?.coerceToText(this)?.toString().orEmpty()
        if (text.isBlank()) {
            showNotice("剪贴板中没有文字", error = false)
            return
        }
        binding.etSource.setText(text)
        binding.etSource.setSelection(text.length)
    }

    private fun copyOutputToClipboard() {
        val out = binding.tvOutput.text?.toString().orEmpty()
        if (out.isBlank()) {
            showNotice("暂无译文可复制", error = false)
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        cm.setPrimaryClip(ClipData.newPlainText("译文", out))
        showNotice("已复制译文", error = false)
    }

    private fun showNotice(message: String, error: Boolean = false) {
        binding.tvNotice.text = message
        binding.tvNotice.setTextColor(
            ContextCompat.getColor(
                this,
                if (error) R.color.longyu_rose else R.color.longyu_accent
            )
        )
    }

    private fun openModelSettingsSheet() {
        val dialog = BottomSheetDialog(this)
        val sb = BottomSheetModelBinding.inflate(layoutInflater)
        dialog.setContentView(sb.root)
        modelSheet = dialog
        sheetBinding = sb

        sb.swPreferGpu.isChecked = preferGpu()
        sb.swPreferGpu.setOnCheckedChangeListener { _, isChecked ->
            prefs.edit().putBoolean("prefer_gpu", isChecked).apply()
            updateEnginePillAndBanner()
        }

        val tierLabels = ModelManager.MODEL_PRESETS.map { it.label }
        val tierAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, tierLabels)
        sb.spModelTier.adapter = tierAdapter
        sb.spModelTier.setSelection(selectedTierIndex())
        sb.spModelTier.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                prefs.edit().putInt("download_tier_index", position).apply()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        val labels = ModelManager.MIRROR_OPTIONS.map { it.first }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, labels)
        sb.spMirror.adapter = adapter
        sb.spMirror.setSelection(selectedMirrorIndex())
        sb.spMirror.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                prefs.edit().putInt("mirror_index", position).apply()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        sb.btnSheetSwitchModel.setOnClickListener {
            val models = localModels
            if (models.size <= 1) return@setOnClickListener
            val items = models.map { m ->
                val gb = String.format("%.2f GB", m.sizeBytes / (1024.0 * 1024.0 * 1024.0))
                "${m.name}（$gb）"
            }.toTypedArray()
            val curIdx = models.indexOfFirst { it.name == activeModel?.name }.coerceAtLeast(0)
            AlertDialog.Builder(this)
                .setTitle("切换当前使用的本地模型")
                .setSingleChoiceItems(items, curIdx) { d, which ->
                    val chosen = models[which]
                    d.dismiss()
                    guardHeavyModelRam(chosen.name, chosen.sizeBytes) {
                        uiScope.launch {
                            modelEngine.unload()
                            prefs.edit().putString("selected_model_name", chosen.name).apply()
                            activeModel = chosen
                            showNotice("已切换模型：${chosen.name}")
                            updateEnginePillAndBanner()
                            refreshBottomSheetUi()
                        }
                    }
                }
                .setNegativeButton("取消", null)
                .show()
        }

        sb.btnSheetRescan.setOnClickListener {
            sb.tvSheetGpuStatus.text = "正在重新检测 Vulkan GPU 与模型…"
            refreshEnvironment(autoPromptIfMissing = false)
        }
        sb.btnSheetDownload.setOnClickListener { confirmAndDownloadFromGitHub(selectedTier()) }
        sb.btnSheetImport.setOnClickListener { launchFilePicker() }
        sb.btnSheetReleaseMem.setOnClickListener {
            uiScope.launch {
                modelEngine.unload()
                showNotice("已释放内存中的模型", error = false)
                refreshBottomSheetUi()
            }
        }
        sb.btnSheetDelete.setOnClickListener {
            val target = activeModel ?: return@setOnClickListener
            AlertDialog.Builder(this)
                .setTitle("删除本地模型")
                .setMessage("确定删除 ${target.name} 以释放存储空间吗？删除后可随时重新从 GitHub 下载。")
                .setPositiveButton("删除") { _, _ ->
                    uiScope.launch {
                        modelEngine.unload()
                        withContext(Dispatchers.IO) { modelManager.deleteModel(target.path) }
                        showNotice("已删除 ${target.name}")
                        refreshEnvironment(autoPromptIfMissing = false)
                    }
                }
                .setNegativeButton("取消", null)
                .show()
        }

        dialog.setOnDismissListener {
            modelSheet = null
            sheetBinding = null
        }

        refreshBottomSheetUi()
        dialog.show()
    }

    private fun refreshBottomSheetUi() {
        val sb = sheetBinding ?: return
        val probe = probeSummary
        val ram = readDeviceRamInfo()
        val ramLine = if (ram != null) {
            String.format("\n设备内存：总计 %.1f GB（当前可用 %.1f GB）", ram.totalGb, ram.availGb)
        } else {
            ""
        }
        sb.tvSheetGpuStatus.text = when {
            probe == null -> "正在探测本机 Vulkan GPU…$ramLine"
            probe.preferredDevice != null -> {
                val d = probe.preferredDevice
                val mem = if (d.totalMiB > 0) "（显存 ${d.totalMiB} MiB，空闲 ${d.freeMiB} MiB）" else ""
                "已检测到 Vulkan GPU：${d.name} $mem\n已加载后端：${probe.backends.joinToString(" / ")}$ramLine"
            }
            else -> "未检测到可用 Vulkan GPU，将使用 ARM 多核 CPU 加速\n已加载后端：${probe.backends.joinToString(" / ")}$ramLine"
        }

        val model = activeModel
        if (model != null) {
            val gb = String.format("%.2f GB", model.sizeBytes / (1024.0 * 1024.0 * 1024.0))
            sb.tvSheetModelInfo.text = "当前模型：${model.name}（$gb）"
            sb.btnSheetSwitchModel.visibility = if (localModels.size > 1) View.VISIBLE else View.GONE
            sb.btnSheetReleaseMem.visibility = if (modelEngine.isModelLoaded) View.VISIBLE else View.GONE
            sb.btnSheetDelete.visibility = View.VISIBLE
        } else {
            sb.tvSheetModelInfo.text = "当前未安装任何 GGUF 模型"
            sb.btnSheetSwitchModel.visibility = View.GONE
            sb.btnSheetReleaseMem.visibility = View.GONE
            sb.btnSheetDelete.visibility = View.GONE
        }

        val freeGb = String.format("%.1f GB", modelManager.availableSpaceBytes() / (1024.0 * 1024.0 * 1024.0))
        sb.tvSheetDirHint.text =
            "免拷贝直放目录：${modelManager.primaryModelsDir().absolutePath}（剩余空间 $freeGb）"
    }
}
