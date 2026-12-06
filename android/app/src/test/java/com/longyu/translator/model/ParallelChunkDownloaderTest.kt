package com.longyu.translator.model

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.Random
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ParallelChunkDownloaderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    /** 纯标准库轻量 HTTP 测试桩，避免依赖 Android 单元测试路径下不可见的 com.sun.net.httpserver。 */
    private class MiniRangeHttpServer(
        private val payload: ByteArray,
        private val supportRange: Boolean = true,
        private val rangeHits: AtomicInteger = AtomicInteger(0)
    ) : AutoCloseable {
        private val socket = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
        private val pool = Executors.newCachedThreadPool()
        private val running = AtomicBoolean(true)

        val port: Int get() = socket.localPort

        init {
            pool.execute {
                while (running.get()) {
                    val client = try {
                        socket.accept()
                    } catch (_: Exception) {
                        break
                    }
                    pool.execute { handle(client) }
                }
            }
        }

        private fun handle(client: Socket) {
            client.use { sock ->
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.ISO_8859_1))
                val requestLine = reader.readLine() ?: return
                val method = requestLine.substringBefore(' ')
                val headers = HashMap<String, String>()
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) break
                    val sep = line.indexOf(':')
                    if (sep > 0) {
                        headers[line.substring(0, sep).trim().lowercase()] = line.substring(sep + 1).trim()
                    }
                }
                val out = sock.getOutputStream()
                if (method == "HEAD") {
                    val sb = StringBuilder("HTTP/1.1 200 OK\r\n")
                    if (supportRange) sb.append("Accept-Ranges: bytes\r\n")
                    sb.append("Content-Length: ${payload.size}\r\n")
                    sb.append("Connection: close\r\n\r\n")
                    out.write(sb.toString().toByteArray(Charsets.ISO_8859_1))
                    out.flush()
                    return
                }
                val range = headers["range"]
                if (supportRange && range != null && range.startsWith("bytes=")) {
                    rangeHits.incrementAndGet()
                    val parts = range.removePrefix("bytes=").split("-")
                    val start = parts[0].toInt()
                    val end = parts.getOrNull(1)?.takeIf { it.isNotEmpty() }?.toInt()?.coerceAtMost(payload.size - 1)
                        ?: (payload.size - 1)
                    val len = end - start + 1
                    val header = "HTTP/1.1 206 Partial Content\r\n" +
                        "Accept-Ranges: bytes\r\n" +
                        "Content-Range: bytes $start-$end/${payload.size}\r\n" +
                        "Content-Length: $len\r\n" +
                        "Connection: close\r\n\r\n"
                    out.write(header.toByteArray(Charsets.ISO_8859_1))
                    out.write(payload, start, len)
                    out.flush()
                } else {
                    val header = "HTTP/1.1 200 OK\r\n" +
                        "Content-Length: ${payload.size}\r\n" +
                        "Connection: close\r\n\r\n"
                    out.write(header.toByteArray(Charsets.ISO_8859_1))
                    out.write(payload)
                    out.flush()
                }
            }
        }

        override fun close() {
            running.set(false)
            runCatching { socket.close() }
            pool.shutdownNow()
        }
    }

    @Test
    fun `8线程并发分块下载与块级断点续传字节级完全一致`() {
        val payload = ByteArray(1_350_000).also { Random(42).nextBytes(it) }
        val rangeHits = AtomicInteger(0)
        MiniRangeHttpServer(payload, supportRange = true, rangeHits = rangeHits).use { server ->
            val url = "http://127.0.0.1:${server.port}/model.part1"
            val target = File(tempFolder.root, "model.part1")
            val chunkSize = 128L * 1024L
            val downloader = ParallelChunkDownloader(concurrency = 8, chunkSizeBytes = chunkSize)

            // 1. 完整 8 线程并发下载
            var maxObservedThreads = 0
            runBlocking {
                downloader.download(url, target, expectedSize = payload.size.toLong()) { snap ->
                    if (snap.activeThreads > maxObservedThreads) maxObservedThreads = snap.activeThreads
                }
            }
            assertArrayEquals(payload, target.readBytes())
            assertTrue("应触发多次并发 Range 分块请求", rangeHits.get() >= 10)
            assertFalse("完成后应清理块状态文件", File(tempFolder.root, "model.part1.chunks").exists())

            // 2. 模拟断点续传：只保留一半已完成块，篡改未完成块并验证续传后完整恢复
            val chunkCount = ((payload.size.toLong() + chunkSize - 1L) / chunkSize).toInt()
            val bitmap = ByteArray(chunkCount) { i -> if (i % 2 == 0) 1 else 0 }
            val corrupted = target.readBytes()
            for (i in 0 until chunkCount) {
                if (bitmap[i].toInt() == 0) {
                    val s = (i * chunkSize).toInt()
                    corrupted[s] = (corrupted[s].toInt() xor 0xFF).toByte()
                }
            }
            target.writeBytes(corrupted)
            File(tempFolder.root, "model.part1.chunks").writeBytes(bitmap)

            val hitsBeforeResume = rangeHits.get()
            runBlocking {
                downloader.download(url, target, expectedSize = payload.size.toLong()) {}
            }
            val resumeHits = rangeHits.get() - hitsBeforeResume
            assertArrayEquals("断点续传后文件内容应逐字节一致", payload, target.readBytes())
            // 只补下未完成的一半块 + 1 次探测请求
            assertEquals(chunkCount / 2 + 1, resumeHits)
        }
    }

    @Test
    fun `服务器不支持Range时平滑降级为单线程下载`() {
        val payload = ByteArray(300_000).also { Random(7).nextBytes(it) }
        MiniRangeHttpServer(payload, supportRange = false).use { server ->
            val url = "http://127.0.0.1:${server.port}/no-range.bin"
            val target = File(tempFolder.root, "no-range.bin")
            val downloader = ParallelChunkDownloader(concurrency = 8, chunkSizeBytes = 64L * 1024L)
            runBlocking {
                downloader.download(url, target, expectedSize = payload.size.toLong()) {}
            }
            assertArrayEquals(payload, target.readBytes())
        }
    }
}
