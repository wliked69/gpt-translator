package com.longyu.translator.model

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import java.io.BufferedInputStream
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * 通用 HTTP 多线程分块下载器（基于 Range 请求 + 固定小块工作池 + 持久化块级断点续传）。
 * - 使用 8 线程动态领取 16 MiB 小块，避免单线程限速与长尾慢连接拖慢整体速度。
 * - 自动解析 302 重定向后的 CDN 直链并复用，遇签名链接过期（403/410）自动刷新。
 * - 若目标站点不支持 Range（返回 200），自动平滑降级为单线程流式下载。
 */
class ParallelChunkDownloader(
    private val concurrency: Int = DEFAULT_CONCURRENCY,
    private val chunkSizeBytes: Long = DEFAULT_CHUNK_SIZE_BYTES,
    private val maxRetriesPerChunk: Int = 3
) {
    companion object {
        const val DEFAULT_CONCURRENCY = 8
        const val DEFAULT_CHUNK_SIZE_BYTES = 16L * 1024L * 1024L
        private const val USER_AGENT = "GptLongyuTranslator-Android/1.1"
    }

    data class ProgressSnapshot(
        val downloadedBytes: Long,
        val totalBytes: Long,
        val speedBytesPerSec: Long,
        val activeThreads: Int
    )

    private data class ProbeInfo(
        val finalUrl: String,
        val contentLength: Long,
        val acceptRanges: Boolean
    )

    suspend fun download(
        url: String,
        target: File,
        expectedSize: Long = 0L,
        onProgress: (ProgressSnapshot) -> Unit
    ) {
        val stateFile = File(target.parentFile, "${target.name}.chunks")

        // 若目标文件已完整且无残留未完成位图，直接跳过
        if (expectedSize > 0L && target.exists() && target.length() == expectedSize && !stateFile.exists()) {
            onProgress(ProgressSnapshot(expectedSize, expectedSize, 0L, 0))
            return
        }

        val probe = probeRemote(url, expectedSize)
        val totalSize = if (expectedSize > 0L) expectedSize else probe.contentLength

        // 目标极小或远端不支持 Range 时平滑降级为单线程下载
        if (!probe.acceptRanges || totalSize <= chunkSizeBytes || concurrency <= 1) {
            stateFile.delete()
            downloadSingleThread(probe.finalUrl, target, totalSize, onProgress)
            return
        }

        val chunkCount = ((totalSize + chunkSizeBytes - 1L) / chunkSizeBytes).toInt()
        val bitmap = ByteArray(chunkCount)
        if (target.exists() && target.length() == totalSize && stateFile.exists() && stateFile.length() == chunkCount.toLong()) {
            stateFile.inputStream().use { it.read(bitmap) }
        } else {
            // 新任务或旧的未完成单线程缓存，重新预分配文件与块位图
            target.parentFile?.mkdirs()
            RandomAccessFile(target, "rw").use { it.setLength(totalSize) }
            stateFile.writeBytes(bitmap)
        }

        val pendingQueue = ConcurrentLinkedQueue<Int>()
        var initialDoneBytes = 0L
        for (i in 0 until chunkCount) {
            if (bitmap[i].toInt() == 1) {
                initialDoneBytes += chunkLength(i, totalSize)
            } else {
                pendingQueue.add(i)
            }
        }

        if (pendingQueue.isEmpty()) {
            stateFile.delete()
            onProgress(ProgressSnapshot(totalSize, totalSize, 0L, 0))
            return
        }

        val downloadedAtomic = AtomicLong(initialDoneBytes)
        val activeAtomic = AtomicInteger(0)
        val directUrlRef = AtomicReference(probe.finalUrl)
        val urlRefreshLock = Any()
        val bitmapLock = Any()
        val progressLock = Any()

        // 1.5 秒滚动窗口计算实时速率，响应迅速且不抖动
        var windowStartMs = System.currentTimeMillis()
        var windowStartBytes = initialDoneBytes
        var lastEmitMs = 0L
        var lastSpeed = 0L

        fun emitProgress(force: Boolean = false) {
            val now = System.currentTimeMillis()
            synchronized(progressLock) {
                if (!force && now - lastEmitMs < 200L) return
                lastEmitMs = now
                val currentBytes = downloadedAtomic.get().coerceAtMost(totalSize)
                val dt = now - windowStartMs
                if (dt >= 500L) {
                    val delta = (currentBytes - windowStartBytes).coerceAtLeast(0L)
                    lastSpeed = delta * 1000L / dt
                    if (dt >= 1800L) {
                        windowStartMs = now
                        windowStartBytes = currentBytes
                    }
                }
                onProgress(
                    ProgressSnapshot(
                        downloadedBytes = currentBytes,
                        totalBytes = totalSize,
                        speedBytesPerSec = lastSpeed,
                        activeThreads = activeAtomic.get()
                    )
                )
            }
        }

        fun refreshDirectUrl(staleUrl: String): String {
            synchronized(urlRefreshLock) {
                if (directUrlRef.get() != staleUrl) {
                    return directUrlRef.get()
                }
                val refreshed = resolveFinalUrl(url)
                directUrlRef.set(refreshed)
                return refreshed
            }
        }

        val workerCount = concurrency.coerceAtMost(pendingQueue.size).coerceAtLeast(1)
        emitProgress(force = true)

        coroutineScope {
            val workers = (0 until workerCount).map {
                async(Dispatchers.IO) {
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val idx = pendingQueue.poll() ?: break
                        val start = idx.toLong() * chunkSizeBytes
                        val len = chunkLength(idx, totalSize)
                        val end = start + len - 1L

                        activeAtomic.incrementAndGet()
                        try {
                            downloadChunkWithRetry(
                                originUrl = url,
                                directUrlRef = directUrlRef,
                                refreshUrl = ::refreshDirectUrl,
                                target = target,
                                start = start,
                                end = end,
                                expectedLen = len,
                                onBytes = { delta ->
                                    downloadedAtomic.addAndGet(delta)
                                    emitProgress()
                                }
                            )
                            synchronized(bitmapLock) {
                                bitmap[idx] = 1
                                RandomAccessFile(stateFile, "rw").use { sf ->
                                    sf.seek(idx.toLong())
                                    sf.writeByte(1)
                                }
                            }
                            emitProgress(force = true)
                        } finally {
                            activeAtomic.decrementAndGet()
                        }
                    }
                }
            }
            workers.awaitAll()
        }

        stateFile.delete()
        onProgress(ProgressSnapshot(totalSize, totalSize, lastSpeed, 0))
    }

    private suspend fun downloadChunkWithRetry(
        originUrl: String,
        directUrlRef: AtomicReference<String>,
        refreshUrl: (String) -> String,
        target: File,
        start: Long,
        end: Long,
        expectedLen: Long,
        onBytes: (Long) -> Unit
    ) {
        var attempt = 0
        var lastErr: Exception? = null
        while (attempt <= maxRetriesPerChunk) {
            currentCoroutineContext().ensureActive()
            var writtenThisAttempt = 0L
            val currentDirect = directUrlRef.get()
            var conn: HttpURLConnection? = null
            try {
                conn = openConnection(currentDirect, "GET", rangeHeader = "bytes=$start-$end")
                val code = conn.responseCode
                if (code == 403 || code == 410 || code == 404) {
                    // GitHub Azure Blob 签名直链可能已过期，重新通过原始地址跳转刷新直链
                    val nextUrl = refreshUrl(currentDirect)
                    if (nextUrl != currentDirect) {
                        conn.disconnect()
                        conn = openConnection(nextUrl, "GET", rangeHeader = "bytes=$start-$end")
                    }
                }
                val finalCode = conn.responseCode
                if (finalCode != HttpURLConnection.HTTP_PARTIAL && finalCode != HttpURLConnection.HTTP_OK) {
                    throw IllegalStateException("分块下载失败（HTTP $finalCode）")
                }

                RandomAccessFile(target, "rw").use { raf ->
                    raf.seek(start)
                    val buf = ByteArray(128 * 1024)
                    BufferedInputStream(conn.inputStream, 128 * 1024).use { input ->
                        if (finalCode == HttpURLConnection.HTTP_OK && start > 0L) {
                            throw IllegalStateException("服务器忽略 Range 请求")
                        }
                        while (writtenThisAttempt < expectedLen) {
                            currentCoroutineContext().ensureActive()
                            val toRead = minOf(buf.size.toLong(), expectedLen - writtenThisAttempt).toInt()
                            val n = input.read(buf, 0, toRead)
                            if (n <= 0) break
                            raf.write(buf, 0, n)
                            writtenThisAttempt += n
                            onBytes(n.toLong())
                        }
                    }
                }

                if (writtenThisAttempt != expectedLen) {
                    throw IllegalStateException("分块未读完整（已读 $writtenThisAttempt / $expectedLen 字节）")
                }
                return
            } catch (e: Exception) {
                if (writtenThisAttempt > 0L) {
                    onBytes(-writtenThisAttempt)
                }
                lastErr = e
                attempt++
                if (attempt > maxRetriesPerChunk) break
                // 失败后刷新重定向直链并短暂退避重试
                runCatching {
                    val fresh = resolveFinalUrl(originUrl)
                    directUrlRef.set(fresh)
                }
                delay(500L * attempt)
            } finally {
                conn?.disconnect()
            }
        }
        throw lastErr ?: IllegalStateException("分块下载失败")
    }

    private suspend fun downloadSingleThread(
        url: String,
        target: File,
        expectedSize: Long,
        onProgress: (ProgressSnapshot) -> Unit
    ) {
        var existing = if (target.exists()) target.length() else 0L
        if (expectedSize > 0L && existing == expectedSize) {
            onProgress(ProgressSnapshot(expectedSize, expectedSize, 0L, 0))
            return
        }
        if (expectedSize > 0L && existing > expectedSize) {
            target.delete()
            existing = 0L
        }

        val range = if (existing > 0L) "bytes=$existing-" else null
        val conn = openConnection(url, "GET", rangeHeader = range)
        try {
            val code = conn.responseCode
            val resumeOk = code == HttpURLConnection.HTTP_PARTIAL && existing > 0L
            if (code != HttpURLConnection.HTTP_OK && !resumeOk) {
                throw IllegalStateException("下载失败（HTTP $code）")
            }
            if (!resumeOk && existing > 0L) {
                target.delete()
                existing = 0L
            }
            val total = if (expectedSize > 0L) {
                expectedSize
            } else {
                val len = conn.contentLengthLong
                if (len > 0L) existing + len else 0L
            }

            target.parentFile?.mkdirs()
            RandomAccessFile(target, "rw").use { raf ->
                raf.seek(existing)
                var current = existing
                var winStartMs = System.currentTimeMillis()
                var winStartBytes = current
                var lastEmit = 0L
                var speed = 0L
                val buf = ByteArray(128 * 1024)
                BufferedInputStream(conn.inputStream, 128 * 1024).use { input ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val n = input.read(buf)
                        if (n <= 0) break
                        raf.write(buf, 0, n)
                        current += n
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 200L) {
                            lastEmit = now
                            val dt = now - winStartMs
                            if (dt >= 500L) {
                                speed = ((current - winStartBytes).coerceAtLeast(0L)) * 1000L / dt
                                if (dt >= 1800L) {
                                    winStartMs = now
                                    winStartBytes = current
                                }
                            }
                            onProgress(ProgressSnapshot(current, total.coerceAtLeast(current), speed, 1))
                        }
                    }
                }
                onProgress(ProgressSnapshot(current, total.coerceAtLeast(current), speed, 0))
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun chunkLength(index: Int, totalSize: Long): Long {
        val start = index.toLong() * chunkSizeBytes
        return minOf(chunkSizeBytes, totalSize - start)
    }

    private fun probeRemote(url: String, expectedSize: Long): ProbeInfo {
        val finalUrl = resolveFinalUrl(url)
        // 用轻量 Range 0-0 探测是否真正支持 206 Partial Content（比仅查 HEAD 更可靠）
        val conn = openConnection(finalUrl, "GET", rangeHeader = "bytes=0-0")
        try {
            val code = conn.responseCode
            if (code == HttpURLConnection.HTTP_PARTIAL) {
                val contentRange = conn.getHeaderField("Content-Range").orEmpty()
                val totalFromRange = contentRange.substringAfter("/", "").trim().toLongOrNull() ?: 0L
                val total = if (totalFromRange > 0L) totalFromRange else expectedSize
                return ProbeInfo(finalUrl, total, acceptRanges = true)
            }
            val len = conn.contentLengthLong.coerceAtLeast(expectedSize)
            val acceptHeader = conn.getHeaderField("Accept-Ranges").orEmpty()
            return ProbeInfo(finalUrl, len, acceptRanges = acceptHeader.equals("bytes", ignoreCase = true))
        } finally {
            conn.disconnect()
        }
    }

    private fun resolveFinalUrl(startUrl: String): String {
        var current = startUrl
        var hops = 0
        while (hops < 8) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                requestMethod = "HEAD"
                instanceFollowRedirects = false
                connectTimeout = 15_000
                readTimeout = 20_000
                setRequestProperty("User-Agent", USER_AGENT)
            }
            val code = try {
                conn.responseCode
            } catch (_: Exception) {
                conn.disconnect()
                return current
            }
            val loc = conn.getHeaderField("Location")
            conn.disconnect()
            if (code in 301..308 && code != 304 && !loc.isNullOrBlank()) {
                current = URL(URL(current), loc).toString()
                hops++
            } else {
                return current
            }
        }
        return current
    }

    private fun openConnection(url: String, method: String, rangeHeader: String? = null): HttpURLConnection {
        var current = url
        var hops = 0
        while (hops < 8) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 45_000
                setRequestProperty("User-Agent", USER_AGENT)
                if (!rangeHeader.isNullOrBlank()) {
                    setRequestProperty("Range", rangeHeader)
                }
            }
            val code = conn.responseCode
            if (code in 301..308 && code != 304) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw IllegalStateException("重定向地址为空")
                current = URL(URL(current), loc).toString()
                hops++
            } else {
                return conn
            }
        }
        throw IllegalStateException("重定向次数过多")
    }
}
