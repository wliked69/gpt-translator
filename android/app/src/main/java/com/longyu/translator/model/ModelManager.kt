package com.longyu.translator.model

import android.content.Context
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * 管理本地 GGUF 模型扫描、手动导入，以及当本地无模型时从 GitHub Release 自动下载、
 * 分片断点续传、流式拼接与 SHA256 完整性校验。
 */
class ModelManager(private val context: Context) {

    companion object {
        const val GITHUB_REPO = "wliked69/gpt-translator"
        const val RELEASE_TAG = "models-v4"
        const val DEFAULT_MANIFEST_URL =
            "https://github.com/$GITHUB_REPO/releases/download/$RELEASE_TAG/manifest.json"
        const val DEFAULT_MODEL_NAME = "qwen3.5-4b-longyu-q4_k_m.gguf"

        val MIRROR_OPTIONS: List<Pair<String, String>> = listOf(
            "GitHub 直连" to "",
            "gh-proxy 镜像加速" to "https://gh-proxy.com/",
            "ghfast 镜像加速" to "https://ghfast.top/"
        )
    }

    data class LocalModelFile(
        val name: String,
        val path: String,
        val sizeBytes: Long,
        val isFinetuned: Boolean
    )

    data class ManifestPart(
        val name: String,
        val url: String,
        val sizeBytes: Long,
        val sha256: String
    )

    data class RemoteManifest(
        val modelName: String,
        val totalBytes: Long,
        val sha256: String,
        val parts: List<ManifestPart>
    )

    data class DownloadProgress(
        val stage: String,
        val downloadedBytes: Long,
        val totalBytes: Long,
        val speedBytesPerSec: Long,
        val partIndex: Int,
        val partCount: Int
    ) {
        val percent: Int
            get() = if (totalBytes > 0L) ((downloadedBytes * 100L) / totalBytes).toInt().coerceIn(0, 100) else 0
    }

    /**
     * 优先使用应用外部专属目录（/Android/data/com.longyu.translator/files/models），
     * 方便用户连接电脑直接拷入 GGUF，免额外存储权限也免双份拷贝。
     */
    fun primaryModelsDir(): File {
        val ext = context.getExternalFilesDir("models")
        val dir = ext ?: File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun allModelDirs(): List<File> {
        val list = mutableListOf<File>()
        context.getExternalFilesDir("models")?.let { list.add(it) }
        val internal = File(context.filesDir, "models")
        if (list.none { it.absolutePath == internal.absolutePath }) {
            list.add(internal)
        }
        return list
    }

    fun scanLocalModels(): List<LocalModelFile> {
        val seen = HashSet<String>()
        val models = mutableListOf<LocalModelFile>()
        for (dir in allModelDirs()) {
            val files = dir.listFiles() ?: continue
            for (f in files) {
                if (!f.isFile) continue
                val lower = f.name.lowercase()
                if (!lower.endsWith(".gguf")) continue
                if (lower.startsWith("mmproj")) continue
                if (f.length() < 1024L * 1024L) continue // 过滤损坏或空文件
                val canonical = runCatching { f.canonicalPath }.getOrDefault(f.absolutePath)
                if (seen.add(canonical)) {
                    models.add(
                        LocalModelFile(
                            name = f.name,
                            path = canonical,
                            sizeBytes = f.length(),
                            isFinetuned = lower.contains("longyu")
                        )
                    )
                }
            }
        }
        models.sortWith(
            compareBy<LocalModelFile>({ !it.isFinetuned }, { it.name.lowercase() }, { it.name })
        )
        return models
    }

    fun availableSpaceBytes(dir: File = primaryModelsDir()): Long {
        return runCatching {
            val stat = StatFs(dir.absolutePath)
            stat.availableBytes
        }.getOrDefault(0L)
    }

    fun deleteModel(path: String): Boolean {
        return runCatching { File(path).delete() }.getOrDefault(false)
    }

    suspend fun importFromUri(
        uri: Uri,
        onProgress: (DownloadProgress) -> Unit
    ): LocalModelFile = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        var displayName = DEFAULT_MODEL_NAME
        var totalSize = 0L
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
                    if (nameIdx >= 0) displayName = cursor.getString(nameIdx) ?: DEFAULT_MODEL_NAME
                    if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) totalSize = cursor.getLong(sizeIdx)
                }
            }

        val safeName = displayName.replace(Regex("[\\\\/:*?\"<>|]"), "_").let {
            if (it.lowercase().endsWith(".gguf")) it else "$it.gguf"
        }
        val destDir = primaryModelsDir()
        if (totalSize > 0 && availableSpaceBytes(destDir) < totalSize + 128L * 1024L * 1024L) {
            throw IllegalStateException("手机可用存储空间不足，至少需要预留 ${(totalSize / (1024 * 1024)) + 128} MB。")
        }

        val tmpFile = File(destDir, "$safeName.import.tmp")
        val finalFile = File(destDir, safeName)
        var copied = 0L
        val startMs = System.currentTimeMillis()
        var lastEmit = 0L

        try {
            resolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                        copied += read
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 180) {
                            lastEmit = now
                            val elapsed = (now - startMs).coerceAtLeast(1L)
                            onProgress(
                                DownloadProgress(
                                    stage = "正在导入本地模型",
                                    downloadedBytes = copied,
                                    totalBytes = totalSize.coerceAtLeast(copied),
                                    speedBytesPerSec = copied * 1000L / elapsed,
                                    partIndex = 1,
                                    partCount = 1
                                )
                            )
                        }
                    }
                    output.fd.sync()
                }
            } ?: throw IllegalStateException("无法读取所选文件")

            if (finalFile.exists()) finalFile.delete()
            if (!tmpFile.renameTo(finalFile)) {
                throw IllegalStateException("保存模型文件失败，请检查存储权限。")
            }
            LocalModelFile(
                name = finalFile.name,
                path = finalFile.canonicalPath,
                sizeBytes = finalFile.length(),
                isFinetuned = finalFile.name.lowercase().contains("longyu")
            )
        } catch (e: Exception) {
            tmpFile.delete()
            throw e
        }
    }

    suspend fun downloadFromGitHub(
        mirrorPrefix: String = "",
        manifestUrl: String = DEFAULT_MANIFEST_URL,
        onProgress: (DownloadProgress) -> Unit
    ): LocalModelFile = withContext(Dispatchers.IO) {
        onProgress(DownloadProgress("正在从 GitHub 获取模型清单…", 0L, 0L, 0L, 0, 1))
        val effectiveManifestUrl = applyMirror(manifestUrl, mirrorPrefix)
        val manifest = fetchManifest(effectiveManifestUrl)

        val destDir = primaryModelsDir()
        val cacheDir = File(destDir, ".download_cache")
        if (!cacheDir.exists()) cacheDir.mkdirs()

        if (availableSpaceBytes(destDir) < manifest.totalBytes + 256L * 1024L * 1024L) {
            val needGb = String.format("%.2f", (manifest.totalBytes + 256L * 1024L * 1024L) / (1024.0 * 1024.0 * 1024.0))
            throw IllegalStateException("手机可用空间不足，至少需要 $needGb GB 空余存储。")
        }

        val partFiles = mutableListOf<File>()
        var finishedPriorParts = 0L

        manifest.parts.forEachIndexed { index, part ->
            currentCoroutineContext().ensureActive()
            val partFile = File(cacheDir, part.name)
            val partUrl = applyMirror(part.url, mirrorPrefix)
            downloadSinglePartWithResume(
                url = partUrl,
                target = partFile,
                expectedSize = part.sizeBytes,
                priorBytes = finishedPriorParts,
                totalModelBytes = manifest.totalBytes,
                partIndex = index + 1,
                partCount = manifest.parts.size,
                onProgress = onProgress
            )
            if (part.sha256.isNotBlank()) {
                onProgress(
                    DownloadProgress(
                        stage = "正在校验分片 ${index + 1}/${manifest.parts.size}…",
                        downloadedBytes = finishedPriorParts + partFile.length(),
                        totalBytes = manifest.totalBytes,
                        speedBytesPerSec = 0L,
                        partIndex = index + 1,
                        partCount = manifest.parts.size
                    )
                )
                val actualHash = sha256File(partFile)
                if (!actualHash.equals(part.sha256, ignoreCase = true)) {
                    partFile.delete()
                    throw IllegalStateException("分片 ${index + 1} 校验不匹配，已自动清理损坏缓存，请重试。")
                }
            }
            finishedPriorParts += partFile.length()
            partFiles.add(partFile)
        }

        // 流式拼接分片并计算整包 SHA256
        val finalFile = File(destDir, manifest.modelName)
        val tmpMerged = File(destDir, "${manifest.modelName}.merging.tmp")
        if (tmpMerged.exists()) tmpMerged.delete()

        val digest = MessageDigest.getInstance("SHA-256")
        var mergedBytes = 0L
        var lastEmit = 0L
        try {
            FileOutputStream(tmpMerged).use { out ->
                val buf = ByteArray(512 * 1024)
                for (partFile in partFiles) {
                    BufferedInputStream(FileInputStream(partFile), 512 * 1024).use { input ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val n = input.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                            digest.update(buf, 0, n)
                            mergedBytes += n
                            val now = System.currentTimeMillis()
                            if (now - lastEmit >= 180) {
                                lastEmit = now
                                onProgress(
                                    DownloadProgress(
                                        stage = "正在合并并校验模型文件…",
                                        downloadedBytes = mergedBytes,
                                        totalBytes = manifest.totalBytes.coerceAtLeast(mergedBytes),
                                        speedBytesPerSec = 0L,
                                        partIndex = manifest.parts.size,
                                        partCount = manifest.parts.size
                                    )
                                )
                            }
                        }
                    }
                }
                out.fd.sync()
            }

            if (manifest.sha256.isNotBlank()) {
                val mergedHash = digest.digest().joinToString("") { "%02x".format(it) }
                if (!mergedHash.equals(manifest.sha256, ignoreCase = true)) {
                    throw IllegalStateException("完整模型 SHA256 校验失败，请重新下载。")
                }
            }

            if (finalFile.exists()) finalFile.delete()
            if (!tmpMerged.renameTo(finalFile)) {
                throw IllegalStateException("写入最终模型文件失败。")
            }
            // 清理临时分片释放双倍空间
            partFiles.forEach { it.delete() }
            cacheDir.delete()

            LocalModelFile(
                name = finalFile.name,
                path = finalFile.canonicalPath,
                sizeBytes = finalFile.length(),
                isFinetuned = finalFile.name.lowercase().contains("longyu")
            )
        } catch (e: Exception) {
            tmpMerged.delete()
            throw e
        }
    }

    private fun applyMirror(url: String, mirrorPrefix: String): String {
        val prefix = mirrorPrefix.trim()
        if (prefix.isEmpty()) return url
        return if (prefix.endsWith("/")) "$prefix$url" else "$prefix/$url"
    }

    private fun fetchManifest(url: String): RemoteManifest {
        val conn = openHttp(url)
        try {
            val code = conn.responseCode
            if (code != HttpURLConnection.HTTP_OK) {
                throw IllegalStateException("无法获取 GitHub 模型清单（HTTP $code），请检查网络或切换镜像加速。")
            }
            val text = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val obj = JSONObject(text)
            val modelName = obj.optString("modelName", DEFAULT_MODEL_NAME)
            val totalBytes = obj.optLong("totalBytes", 0L)
            val sha256 = obj.optString("sha256", "")
            val partsArr = obj.getJSONArray("parts")
            val parts = mutableListOf<ManifestPart>()
            for (i in 0 until partsArr.length()) {
                val p = partsArr.getJSONObject(i)
                parts.add(
                    ManifestPart(
                        name = p.getString("name"),
                        url = p.getString("url"),
                        sizeBytes = p.optLong("sizeBytes", 0L),
                        sha256 = p.optString("sha256", "")
                    )
                )
            }
            if (parts.isEmpty()) {
                throw IllegalStateException("模型清单为空。")
            }
            return RemoteManifest(modelName, totalBytes, sha256, parts)
        } finally {
            conn.disconnect()
        }
    }

    private suspend fun downloadSinglePartWithResume(
        url: String,
        target: File,
        expectedSize: Long,
        priorBytes: Long,
        totalModelBytes: Long,
        partIndex: Int,
        partCount: Int,
        onProgress: (DownloadProgress) -> Unit
    ) {
        var existing = if (target.exists()) target.length() else 0L
        if (expectedSize > 0 && existing == expectedSize) {
            onProgress(
                DownloadProgress(
                    stage = "分片 $partIndex/$partCount 已缓存，跳过",
                    downloadedBytes = priorBytes + existing,
                    totalBytes = totalModelBytes,
                    speedBytesPerSec = 0L,
                    partIndex = partIndex,
                    partCount = partCount
                )
            )
            return
        }
        if (expectedSize > 0 && existing > expectedSize) {
            target.delete()
            existing = 0L
        }

        val conn = openHttp(url, rangeStart = existing)
        try {
            val code = conn.responseCode
            val resumeAccepted = code == HttpURLConnection.HTTP_PARTIAL && existing > 0
            if (code != HttpURLConnection.HTTP_OK && !resumeAccepted) {
                throw IllegalStateException("下载分片 $partIndex 失败（HTTP $code），可切换镜像后重试。")
            }
            if (!resumeAccepted && existing > 0) {
                target.delete()
                existing = 0L
            }

            RandomAccessFile(target, "rw").use { raf ->
                raf.seek(existing)
                var current = existing
                var sessionBytes = 0L
                val startMs = System.currentTimeMillis()
                var lastEmit = 0L
                val buf = ByteArray(128 * 1024)

                BufferedInputStream(conn.inputStream, 128 * 1024).use { input ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val n = input.read(buf)
                        if (n <= 0) break
                        raf.write(buf, 0, n)
                        current += n
                        sessionBytes += n
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 200) {
                            lastEmit = now
                            val elapsed = (now - startMs).coerceAtLeast(1L)
                            onProgress(
                                DownloadProgress(
                                    stage = "正在下载 4B 模型（分片 $partIndex/$partCount）",
                                    downloadedBytes = priorBytes + current,
                                    totalBytes = totalModelBytes.coerceAtLeast(priorBytes + current),
                                    speedBytesPerSec = sessionBytes * 1000L / elapsed,
                                    partIndex = partIndex,
                                    partCount = partCount
                                )
                            )
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun openHttp(url: String, rangeStart: Long = 0L): HttpURLConnection {
        var currentUrl = url
        var redirects = 0
        while (redirects < 8) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "GptLongyuTranslator-Android/1.0")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in 301..308 && code != 304) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw IllegalStateException("下载重定向地址为空")
                currentUrl = URL(URL(currentUrl), loc).toString()
                redirects++
            } else {
                return conn
            }
        }
        throw IllegalStateException("下载重定向次数过多")
    }

    private suspend fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(256 * 1024)
        BufferedInputStream(FileInputStream(file), 256 * 1024).use { input ->
            while (true) {
                currentCoroutineContext().ensureActive()
                val n = input.read(buf)
                if (n <= 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
