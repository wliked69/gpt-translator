"""8 线程并发分块断点续传模型下载器的端到端本地桩测试。"""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import tempfile
import threading
import unittest

from longyu.model_downloader import (
    DownloadCancelled,
    DownloadError,
    download_file_parallel,
    download_model_from_github,
)


def _start_range_server(routes, *, support_range=True, range_hits=None, slow_chunk_sec=0.0):
    hits_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def do_HEAD(self):
            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            if support_range:
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self):
            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if support_range and rng and rng.startswith("bytes="):
                if range_hits is not None:
                    with hits_lock:
                        range_hits[0] += 1
                spec = rng.removeprefix("bytes=")
                start_s, _, end_s = spec.partition("-")
                start = int(start_s)
                end = min(int(end_s), len(payload) - 1) if end_s else len(payload) - 1
                chunk = payload[start:end + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                if slow_chunk_sec > 0 and len(chunk) > 1:
                    time_slice = max(1, len(chunk) // 4)
                    for offset in range(0, len(chunk), time_slice):
                        self.wfile.write(chunk[offset:offset + time_slice])
                        self.wfile.flush()
                        threading.Event().wait(slow_chunk_sec)
                else:
                    self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class ModelDownloaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_8线程并发分块下载与块级断点续传字节一致(self):
        rng = random.Random(42)
        payload = rng.randbytes(1_350_000)
        range_hits = [0]
        server, thread = _start_range_server({"/model.part1": payload}, support_range=True, range_hits=range_hits)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(2)))

        url = f"http://127.0.0.1:{server.server_port}/model.part1"
        target = self.tmp / "model.part1"
        chunk_size = 128 * 1024
        observed = []

        download_file_parallel(
            url, target, expected_size=len(payload), concurrency=8, chunk_size=chunk_size,
            progress_cb=lambda cur, tot, spd, th: observed.append((cur, tot, th)),
        )
        self.assertEqual(target.read_bytes(), payload)
        self.assertGreaterEqual(range_hits[0], 10)
        self.assertFalse((self.tmp / "model.part1.chunks").exists())
        self.assertEqual(observed[-1][0], len(payload))

        # 模拟断点续传：只留一半已完成块并篡改未完成块
        chunk_count = (len(payload) + chunk_size - 1) // chunk_size
        bitmap = bytearray(1 if i % 2 == 0 else 0 for i in range(chunk_count))
        corrupted = bytearray(payload)
        for i, done in enumerate(bitmap):
            if not done:
                corrupted[i * chunk_size] ^= 0xFF
        target.write_bytes(bytes(corrupted))
        (self.tmp / "model.part1.chunks").write_bytes(bytes(bitmap))

        hits_before = range_hits[0]
        download_file_parallel(url, target, expected_size=len(payload), concurrency=8, chunk_size=chunk_size)
        self.assertEqual(target.read_bytes(), payload)
        # 仅补下未完成的一半块 + 1 次 Range 探测请求
        self.assertEqual(range_hits[0] - hits_before, chunk_count // 2 + 1)
        self.assertFalse((self.tmp / "model.part1.chunks").exists())

    def test_不支持Range时降级单线程下载且字节一致(self):
        payload = random.Random(7).randbytes(300_000)
        server, thread = _start_range_server({"/no-range.bin": payload}, support_range=False)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(2)))

        target = self.tmp / "no-range.bin"
        download_file_parallel(
            f"http://127.0.0.1:{server.server_port}/no-range.bin",
            target, expected_size=len(payload), concurrency=8, chunk_size=64 * 1024,
        )
        self.assertEqual(target.read_bytes(), payload)

    def test_取消事件触发中断并保留块级断点位图(self):
        payload = random.Random(19).randbytes(800_000)
        server, thread = _start_range_server({"/slow.bin": payload}, support_range=True, slow_chunk_sec=0.04)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(2)))

        cancel = threading.Event()
        target = self.tmp / "slow.bin"

        def cancel_soon(cur, tot, spd, th):
            if cur > 0:
                cancel.set()

        with self.assertRaises(DownloadCancelled):
            download_file_parallel(
                f"http://127.0.0.1:{server.server_port}/slow.bin",
                target, expected_size=len(payload), concurrency=4, chunk_size=64 * 1024,
                cancel_event=cancel, progress_cb=cancel_soon,
            )
        self.assertTrue((self.tmp / "slow.bin.chunks").is_file())

        # 取消后再次调用可无缝续传至完整文件
        download_file_parallel(
            f"http://127.0.0.1:{server.server_port}/slow.bin",
            target, expected_size=len(payload), concurrency=4, chunk_size=64 * 1024,
        )
        self.assertEqual(target.read_bytes(), payload)

    def test_多片拉取校验合并清理缓存与损坏拒绝(self):
        rng = random.Random(99)
        part1 = rng.randbytes(400_000)
        part2 = rng.randbytes(320_000)
        full = part1 + part2

        routes = {"/part1": part1, "/part2": part2}
        server, thread = _start_range_server(routes, support_range=True)
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(2)))

        base = f"http://127.0.0.1:{server.server_port}"
        manifest = {
            "modelName": "qwen3.5-4b-longyu-q4_k_m.gguf",
            "totalBytes": len(full),
            "sha256": hashlib.sha256(full).hexdigest(),
            "parts": [
                {"name": "p.part1", "url": f"{base}/part1", "sizeBytes": len(part1),
                 "sha256": hashlib.sha256(part1).hexdigest()},
                {"name": "p.part2", "url": f"{base}/part2", "sizeBytes": len(part2),
                 "sha256": hashlib.sha256(part2).hexdigest()},
            ],
        }
        routes["/manifest.json"] = json.dumps(manifest).encode("utf-8")

        stages = []
        models_dir = self.tmp / "models"
        output = download_model_from_github(
            models_dir, manifest_url=f"{base}/manifest.json", concurrency=4, chunk_size=64 * 1024,
            progress_cb=lambda info: stages.append(info["stage"]),
        )
        self.assertEqual(output, models_dir / "qwen3.5-4b-longyu-q4_k_m.gguf")
        self.assertEqual(output.read_bytes(), full)
        self.assertFalse((models_dir / ".download_cache").exists())
        self.assertTrue(any("分片 1/2" in s for s in stages))
        self.assertTrue(any("分片 2/2" in s for s in stages))

        # 校验分片 SHA256 不匹配时拒绝并清理损坏缓存
        bad_manifest = dict(manifest)
        bad_manifest["parts"] = [dict(manifest["parts"][0], sha256="0" * 64), manifest["parts"][1]]
        routes["/bad_manifest.json"] = json.dumps(bad_manifest).encode("utf-8")
        bad_dir = self.tmp / "models_bad"
        with self.assertRaises(DownloadError) as ctx:
            download_model_from_github(
                bad_dir, manifest_url=f"{base}/bad_manifest.json", concurrency=4, chunk_size=64 * 1024,
            )
        self.assertIn("校验失败", str(ctx.exception))
        self.assertFalse((bad_dir / ".download_cache" / "p.part1").exists())

    def test_解析官方CUDA与ROCm运行时并精简解压核心文件(self):
        import zipfile
        from longyu.model_downloader import (
            _extract_runtime_zip,
            _select_backend_assets,
            _select_lemonade_rocm_asset,
            infer_amd_rocm_arch,
        )

        self.assertEqual(infer_amd_rocm_arch(["AMD Radeon RX 9070 XT"]), "gfx120X")
        self.assertEqual(infer_amd_rocm_arch(["AMD Radeon RX 7900 XTX"]), "gfx110X")
        self.assertEqual(infer_amd_rocm_arch(["AMD Radeon RX 6800 XT"]), "gfx103X")
        self.assertIsNone(infer_amd_rocm_arch(["NVIDIA GeForce RTX 4090"]))

        lemonade_releases = [{
            "tag_name": "b1424",
            "assets": [
                {"name": "llama-b1424-windows-rocm-gfx120X-x64.zip", "size": 606715484, "browser_download_url": "https://example.com/gfx120x.zip"},
                {"name": "llama-b1424-windows-rocm-gfx110X-x64.zip", "size": 579165160, "browser_download_url": "https://example.com/gfx110x.zip"},
            ],
        }]
        picked_9070 = _select_lemonade_rocm_asset(lemonade_releases, "gfx120X")
        self.assertEqual((picked_9070["tag"], picked_9070["arch"]), ("b1424", "gfx120X"))
        self.assertIn("gfx120X", picked_9070["files"][0]["name"])

        releases = [
            {"tag_name": "v1.3.0", "assets": []},
            {
                "tag_name": "b13895",
                "assets": [
                    {"name": "llama-b13895-bin-win-rocm-10.0-x64.zip", "size": 435046575, "browser_download_url": "https://example.com/rocm.zip"},
                    {"name": "llama-b13895-bin-win-cuda-12.4-x64.zip", "size": 394650831, "browser_download_url": "https://example.com/cuda124.zip"},
                    {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "size": 391443627, "browser_download_url": "https://example.com/cudart124.zip"},
                    {"name": "llama-b13895-bin-win-cuda-13.5-x64.zip", "size": 231772899, "browser_download_url": "https://example.com/cuda135.zip"},
                ],
            },
        ]
        rocm_plan = _select_backend_assets(releases, "rocm")
        self.assertEqual((rocm_plan["tag"], len(rocm_plan["files"])), ("b13895", 1))
        self.assertIn("rocm", rocm_plan["files"][0]["name"])

        cuda_plan = _select_backend_assets(releases, "cuda")
        self.assertEqual([f["name"] for f in cuda_plan["files"]], [
            "llama-b13895-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
        ])

        zip_path = self.tmp / "rocm.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("pkg/llama-server.exe", b"EXE")
            zf.writestr("pkg/ggml-hip.dll", b"DLL")
            zf.writestr("pkg/rocblas/library/TensileLibrary.dat", b"DAT")
            zf.writestr("pkg/llama-cli.exe", b"SKIP")
        out_dir = self.tmp / "runtime" / "rocm"
        _extract_runtime_zip(zip_path, out_dir)
        self.assertTrue((out_dir / "llama-server.exe").is_file())
        self.assertTrue((out_dir / "ggml-hip.dll").is_file())
        self.assertTrue((out_dir / "rocblas" / "library" / "TensileLibrary.dat").is_file())
        self.assertFalse((out_dir / "llama-cli.exe").exists())


if __name__ == "__main__":
    unittest.main()
