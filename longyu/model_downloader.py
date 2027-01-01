"""从 GitHub Releases 8 线程分块断点续传下载 GGUF 模型并校验 SHA256。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from urllib import error, parse, request


GITHUB_REPO = "wliked69/gpt-translator"
RELEASE_TAG = "models-v7-9b"
DEFAULT_MANIFEST_URL = f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/manifest.json"
DEFAULT_MODEL_NAME = "qwen3.5-9b-longyu-q4_k_m.gguf"
DEFAULT_CONCURRENCY = 8
DEFAULT_CHUNK_SIZE = 16 * 1024 * 1024
USER_AGENT = "GptLongyuTranslator-Desktop/1.2"

MODEL_PRESETS = (
    {
        "id": "9b-v7",
        "label": "9B 纯翻译旗舰版 v7（5.29 GB，推荐）",
        "short": "9B",
        "tag": "models-v7-9b",
        "modelName": "qwen3.5-9b-longyu-q4_k_m.gguf",
        "manifestUrl": f"https://github.com/{GITHUB_REPO}/releases/download/models-v7-9b/manifest.json",
        "sizeText": "5.29 GB",
    },
    {
        "id": "4b-v4",
        "label": "4B 轻量版 v4（2.55 GB，低显存）",
        "short": "4B",
        "tag": "models-v4",
        "modelName": "qwen3.5-4b-longyu-q4_k_m.gguf",
        "manifestUrl": f"https://github.com/{GITHUB_REPO}/releases/download/models-v4/manifest.json",
        "sizeText": "2.55 GB",
    },
)

MIRROR_OPTIONS = (
    ("GitHub 直连（8线程）", ""),
    ("gh-proxy 镜像加速（8线程）", "https://gh-proxy.com/"),
    ("ghfast 镜像加速（8线程）", "https://ghfast.top/"),
    ("hk.gh-proxy 香港镜像（8线程）", "https://hk.gh-proxy.com/"),
)


class DownloadCancelled(Exception):
    """用户主动暂停或取消下载。"""


class DownloadError(Exception):
    """下载、空间检查或校验失败。"""


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _apply_mirror(url, mirror_prefix):
    prefix = (mirror_prefix or "").strip()
    if not prefix:
        return url
    return f"{prefix}{url}" if prefix.endswith("/") else f"{prefix}/{url}"


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled("已暂停下载，下次将继续断点续传。")


def _open_http(url, method="GET", range_header=None, timeout=30):
    opener = request.build_opener(_NoRedirect)
    current = url
    for _ in range(8):
        headers = {"User-Agent": USER_AGENT}
        if range_header:
            headers["Range"] = range_header
        req = request.Request(current, headers=headers, method=method)
        try:
            resp = opener.open(req, timeout=timeout)
            return resp, current
        except error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location")
                exc.close()
                if not loc:
                    raise DownloadError("下载重定向地址为空。") from None
                current = parse.urljoin(current, loc)
                continue
            code = exc.code
            exc.close()
            raise DownloadError(f"请求失败（HTTP {code}），请检查网络或切换镜像线路。") from None
        except (error.URLError, OSError, TimeoutError) as exc:
            raise DownloadError(f"网络连接异常：{exc}") from None
    raise DownloadError("下载重定向次数过多。")


def _resolve_final_url(url, timeout=20):
    try:
        resp, final_url = _open_http(url, method="HEAD", timeout=timeout)
        resp.close()
        return final_url
    except DownloadError:
        return url


def _probe_remote(url, expected_size=0, timeout=25):
    final_url = _resolve_final_url(url, timeout=timeout)
    resp, resolved = _open_http(final_url, method="GET", range_header="bytes=0-0", timeout=timeout)
    try:
        code = getattr(resp, "status", 200)
        if code == 206:
            cr = resp.headers.get("Content-Range", "")
            total = 0
            if "/" in cr:
                tail = cr.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total = int(tail)
            return resolved, (total or expected_size), True
        cl = resp.headers.get("Content-Length", "")
        total = int(cl) if cl.isdigit() else expected_size
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
        return resolved, max(total, expected_size), accept_ranges
    finally:
        resp.close()


def _download_single_thread(url, target, expected_size, cancel_event, progress_cb, timeout_sec):
    existing = target.stat().st_size if target.exists() else 0
    if expected_size > 0 and existing == expected_size:
        if progress_cb:
            progress_cb(expected_size, expected_size, 0, 0)
        return
    if expected_size > 0 and existing > expected_size:
        target.unlink(missing_ok=True)
        existing = 0

    range_hdr = f"bytes={existing}-" if existing > 0 else None
    resp, _ = _open_http(url, method="GET", range_header=range_hdr, timeout=timeout_sec)
    try:
        code = getattr(resp, "status", 200)
        resume_ok = code == 206 and existing > 0
        if code not in (200, 206):
            raise DownloadError(f"下载失败（HTTP {code}）。")
        if not resume_ok and existing > 0:
            target.unlink(missing_ok=True)
            existing = 0
        cl = resp.headers.get("Content-Length", "")
        total = expected_size if expected_size > 0 else (existing + int(cl) if cl.isdigit() else 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+b" if target.exists() and existing > 0 else "wb"
        win_start = time.monotonic()
        win_bytes = existing
        last_emit = 0.0
        speed = 0
        current = existing
        with target.open(mode) as fh:
            fh.seek(existing)
            while True:
                _check_cancel(cancel_event)
                block = resp.read(128 * 1024)
                if not block:
                    break
                fh.write(block)
                current += len(block)
                now = time.monotonic()
                if progress_cb and now - last_emit >= 0.2:
                    last_emit = now
                    dt = now - win_start
                    if dt >= 0.5:
                        speed = int(max(0, current - win_bytes) / dt)
                        if dt >= 1.8:
                            win_start, win_bytes = now, current
                    progress_cb(current, max(total, current), speed, 1)
        if progress_cb:
            progress_cb(current, max(total, current), speed, 0)
    finally:
        resp.close()


def download_file_parallel(url, target_path, *, expected_size=0, concurrency=DEFAULT_CONCURRENCY,
                           chunk_size=DEFAULT_CHUNK_SIZE, max_retries=3, cancel_event=None,
                           progress_cb=None, timeout_sec=45):
    """8 线程并发分块下载单个大文件，支持块级位图持久化断点续传与不支持 Range 时平滑降级。"""
    target = Path(target_path)
    state_file = target.parent / f"{target.name}.chunks"

    if expected_size > 0 and target.is_file() and target.stat().st_size == expected_size and not state_file.exists():
        if progress_cb:
            progress_cb(expected_size, expected_size, 0, 0)
        return

    _check_cancel(cancel_event)
    final_url, total_size, accept_ranges = _probe_remote(url, expected_size=expected_size, timeout=timeout_sec)
    if expected_size > 0:
        total_size = expected_size

    if not accept_ranges or total_size <= chunk_size or concurrency <= 1:
        state_file.unlink(missing_ok=True)
        _download_single_thread(final_url, target, total_size, cancel_event, progress_cb, timeout_sec)
        return

    chunk_count = (total_size + chunk_size - 1) // chunk_size
    if (target.is_file() and target.stat().st_size == total_size and
            state_file.is_file() and state_file.stat().st_size == chunk_count):
        bitmap = bytearray(state_file.read_bytes())
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            fh.truncate(total_size)
        bitmap = bytearray(chunk_count)
        state_file.write_bytes(bitmap)

    def chunk_len(idx):
        return min(chunk_size, total_size - idx * chunk_size)

    pending = queue.Queue()
    done_bytes = 0
    for idx in range(chunk_count):
        if bitmap[idx] == 1:
            done_bytes += chunk_len(idx)
        else:
            pending.put(idx)

    if pending.empty():
        state_file.unlink(missing_ok=True)
        if progress_cb:
            progress_cb(total_size, total_size, 0, 0)
        return

    lock = threading.Lock()
    url_lock = threading.Lock()
    state = {
        "downloaded": done_bytes,
        "active": 0,
        "direct_url": final_url,
        "win_start": time.monotonic(),
        "win_bytes": done_bytes,
        "last_emit": 0.0,
        "speed": 0,
    }
    abort_event = threading.Event()

    def is_stopped():
        return abort_event.is_set() or (cancel_event is not None and cancel_event.is_set())

    def emit(force=False):
        if not progress_cb:
            return
        now = time.monotonic()
        with lock:
            if not force and now - state["last_emit"] < 0.2:
                return
            state["last_emit"] = now
            cur = min(state["downloaded"], total_size)
            dt = now - state["win_start"]
            if dt >= 0.5:
                state["speed"] = int(max(0, cur - state["win_bytes"]) / dt)
                if dt >= 1.8:
                    state["win_start"] = now
                    state["win_bytes"] = cur
            snap = (cur, total_size, state["speed"], state["active"])
        progress_cb(*snap)

    def refresh_url(stale):
        with url_lock:
            if state["direct_url"] != stale:
                return state["direct_url"]
            refreshed = _resolve_final_url(url, timeout=timeout_sec)
            state["direct_url"] = refreshed
            return refreshed

    def worker():
        while not is_stopped():
            try:
                idx = pending.get_nowait()
            except queue.Empty:
                return
            start = idx * chunk_size
            expected = chunk_len(idx)
            end = start + expected - 1
            with lock:
                state["active"] += 1
            try:
                last_err = None
                for attempt in range(max_retries + 1):
                    if is_stopped():
                        raise DownloadCancelled("已暂停下载，下次将继续断点续传。")
                    written = 0
                    direct = state["direct_url"]
                    resp = None
                    try:
                        try:
                            resp, _ = _open_http(direct, method="GET", range_header=f"bytes={start}-{end}",
                                                 timeout=timeout_sec)
                        except DownloadError as exc:
                            if any(code in str(exc) for code in ("HTTP 403", "HTTP 410", "HTTP 404")):
                                fresh = refresh_url(direct)
                                resp, _ = _open_http(fresh, method="GET", range_header=f"bytes={start}-{end}",
                                                     timeout=timeout_sec)
                            else:
                                raise
                        code = getattr(resp, "status", 200)
                        if code == 200 and start > 0:
                            raise DownloadError("服务器忽略了分块 Range 请求。")
                        with target.open("r+b") as fh:
                            fh.seek(start)
                            while written < expected:
                                if is_stopped():
                                    raise DownloadCancelled("已暂停下载，下次将继续断点续传。")
                                piece = resp.read(min(128 * 1024, expected - written))
                                if not piece:
                                    break
                                fh.write(piece)
                                n = len(piece)
                                written += n
                                with lock:
                                    state["downloaded"] += n
                                emit()
                        if written != expected:
                            raise DownloadError(f"分块读取不完整（{written}/{expected} 字节）。")
                        with lock:
                            bitmap[idx] = 1
                            with state_file.open("r+b") as sf:
                                sf.seek(idx)
                                sf.write(b"\x01")
                        emit(force=True)
                        last_err = None
                        break
                    except DownloadCancelled:
                        if written:
                            with lock:
                                state["downloaded"] -= written
                        raise
                    except Exception as exc:
                        if written:
                            with lock:
                                state["downloaded"] -= written
                        last_err = exc
                        if attempt < max_retries and not is_stopped():
                            refresh_url(direct)
                            time.sleep(0.5 * (attempt + 1))
                    finally:
                        if resp is not None:
                            resp.close()
                if last_err is not None:
                    abort_event.set()
                    raise last_err
            finally:
                with lock:
                    state["active"] -= 1

    emit(force=True)
    workers = max(1, min(concurrency, pending.qsize()))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker) for _ in range(workers)]
        first_err = None
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                abort_event.set()
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            if isinstance(first_err, DownloadCancelled):
                raise first_err
            raise DownloadError(str(first_err)) from None

    _check_cancel(cancel_event)
    state_file.unlink(missing_ok=True)
    emit(force=True)


def _sha256_file(path, cancel_event=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            _check_cancel(cancel_event)
            block = fh.read(512 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def fetch_remote_manifest(manifest_url=DEFAULT_MANIFEST_URL, *, mirror_prefix="", timeout_sec=20):
    url = _apply_mirror(manifest_url, mirror_prefix)
    resp, _ = _open_http(url, method="GET", timeout=timeout_sec)
    try:
        raw = resp.read().decode("utf-8")
    finally:
        resp.close()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise DownloadError(f"模型清单格式错误：{exc}") from None
    parts = data.get("parts") or []
    if not parts:
        raise DownloadError("模型清单中没有可下载的分片。")
    return {
        "modelName": data.get("modelName") or DEFAULT_MODEL_NAME,
        "totalBytes": int(data.get("totalBytes") or 0),
        "sha256": str(data.get("sha256") or ""),
        "parts": [
            {
                "name": str(p["name"]),
                "url": str(p["url"]),
                "sizeBytes": int(p.get("sizeBytes") or 0),
                "sha256": str(p.get("sha256") or ""),
            }
            for p in parts
        ],
    }


def download_model_from_github(models_dir, *, mirror_prefix="", manifest_url=DEFAULT_MANIFEST_URL,
                               concurrency=DEFAULT_CONCURRENCY, chunk_size=DEFAULT_CHUNK_SIZE,
                               cancel_event=None, progress_cb=None):
    """从 GitHub Release 拉取清单、8 线程并发下载全部分片、校验并合并输出到 models_dir。"""
    dest_dir = Path(models_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = dest_dir / ".download_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def report(stage, downloaded, total, speed=0, threads=0, part_idx=0, part_cnt=1):
        if not progress_cb:
            return
        pct = min(100, int(downloaded * 100 / total)) if total > 0 else 0
        progress_cb({
            "stage": stage,
            "downloadedBytes": downloaded,
            "totalBytes": total,
            "percent": pct,
            "speedBytesPerSec": speed,
            "activeThreads": threads,
            "partIndex": part_idx,
            "partCount": part_cnt,
        })

    _check_cancel(cancel_event)
    report("正在从 GitHub 获取模型清单…", 0, 0)
    manifest = fetch_remote_manifest(manifest_url, mirror_prefix=mirror_prefix)
    total_bytes = manifest["totalBytes"]
    parts = manifest["parts"]

    free_bytes = shutil.disk_usage(dest_dir).free
    need_bytes = total_bytes + 512 * 1024 * 1024
    if total_bytes > 0 and free_bytes < need_bytes:
        need_gb = need_bytes / (1024 ** 3)
        raise DownloadError(f"目标磁盘空间不足，请至少预留 {need_gb:.2f} GB 可用空间。")

    model_lower = manifest["modelName"].lower()
    size_tag = "9B" if "9b" in model_lower else ("4B" if "4b" in model_lower else "离线")

    part_files = []
    finished_prior = 0
    for idx, part in enumerate(parts, 1):
        _check_cancel(cancel_event)
        part_file = cache_dir / part["name"]
        part_url = _apply_mirror(part["url"], mirror_prefix)
        download_file_parallel(
            part_url,
            part_file,
            expected_size=part["sizeBytes"],
            concurrency=concurrency,
            chunk_size=chunk_size,
            cancel_event=cancel_event,
            progress_cb=lambda cur, tot, spd, th, i=idx, prior=finished_prior: report(
                f"8 线程下载 {size_tag} 模型（分片 {i}/{len(parts)}）",
                prior + cur,
                max(total_bytes, prior + tot),
                spd,
                th,
                i,
                len(parts),
            ),
        )
        if part["sha256"]:
            report(f"正在校验分片 {idx}/{len(parts)}…", finished_prior + part_file.stat().st_size,
                   total_bytes, 0, 0, idx, len(parts))
            actual = _sha256_file(part_file, cancel_event=cancel_event)
            if actual.lower() != part["sha256"].lower():
                part_file.unlink(missing_ok=True)
                (cache_dir / f"{part['name']}.chunks").unlink(missing_ok=True)
                raise DownloadError(f"分片 {idx} 校验失败，已清理损坏缓存，请重试。")
        finished_prior += part_file.stat().st_size
        part_files.append(part_file)

    final_file = dest_dir / manifest["modelName"]
    tmp_merged = dest_dir / f"{manifest['modelName']}.merging.tmp"
    tmp_merged.unlink(missing_ok=True)
    digest = hashlib.sha256()
    merged = 0
    last_emit = 0.0
    try:
        with tmp_merged.open("wb") as out:
            for pf in part_files:
                with pf.open("rb") as src:
                    while True:
                        _check_cancel(cancel_event)
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        merged += len(chunk)
                        now = time.monotonic()
                        if now - last_emit >= 0.2:
                            last_emit = now
                            report("正在合并并校验完整模型…", merged, max(total_bytes, merged), 0, 0, len(parts), len(parts))
            out.flush()
            os.fsync(out.fileno())
        if manifest["sha256"] and digest.hexdigest().lower() != manifest["sha256"].lower():
            raise DownloadError("完整模型 SHA256 校验失败，请重新下载。")
        os.replace(tmp_merged, final_file)
        for pf in part_files:
            pf.unlink(missing_ok=True)
        shutil.rmtree(cache_dir, ignore_errors=True)
        report("模型下载完成", final_file.stat().st_size, final_file.stat().st_size, 0, 0, len(parts), len(parts))
        return final_file
    except Exception:
        tmp_merged.unlink(missing_ok=True)
        raise
