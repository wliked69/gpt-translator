"""按需托管 llama.cpp，自动探测可用 GPU 并在不可用或失败时回退 CPU。"""

import atexit
from contextlib import closing
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib import error, request

from .prompts import parse_ai_translation_response, translation_draft, translation_messages
from .provider_io import (ProviderError, _SocketGuard, _await_io, _chat_completion, _check_cancel, _check_selection,
                          _kill_tree, _opener, _timeout)


_WINDOWS = os.name == "nt"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_TIMEOUT = "等待内置小模型加载或生成译文超时。"
_DEVICE_CACHE_TTL_SEC = 30.0
_MIN_GPU_FREE_MIB = 1024
_VRAM_HEADROOM_MIB = 1024
_UNKNOWN_FREE_EXTRA_MIB = 512
_DEVICE_CACHE_LOCK = threading.Lock()
_DEVICE_CACHE = {}

_DEVICE_LINE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_.-]*)\s*:\s*(.+?)\s*\(\s*(\d+)\s*MiB(?:\s*,\s*(\d+)\s*MiB\s+free)?\s*\)\s*$",
    re.IGNORECASE,
)
_SOFTWARE_DEVICE_RE = re.compile(
    r"\b(?:llvmpipe|lavapipe|swiftshader|warp|emulation|software(?:\s+renderer)?)\b|"
    r"microsoft\s+basic\s+render|basic\s+render\s+driver",
    re.IGNORECASE,
)
_DISCRETE_GPU_RE = re.compile(
    r"\b(?:rtx|gtx|geforce|quadro|tesla|titan|radeon\s+rx|radeon\s+pro|radeon\s+vii|"
    r"instinct|firepro|arc(?:\(tm\))?\s+[ab]\d|apple\s+m\d)\b|\bnvidia\b",
    re.IGNORECASE,
)
_INTEGRATED_GPU_RE = re.compile(
    r"radeon(?:\(tm\))?\s+graphics\b|radeon(?:\(tm\))?\s+vega\b|radeon(?:\(tm\))?\s+\d{3}m\b|"
    r"intel(?:\(r\))?\s+(?:u?hd|iris|graphics)\b|arc(?:\(tm\))?\s+(?:graphics|\d{3}v)\b|"
    r"\b(?:integrated|igpu|apu|uma)\b",
    re.IGNORECASE,
)
_GPU_BACKEND_GLOBS = ("ggml-vulkan.*", "ggml-cuda.*", "ggml-hip.*", "ggml-sycl.*", "ggml-metal.*")
_PARAM_BILLIONS_RE = re.compile(r"(?:^|[-_.])(\d+(?:\.\d+)?)b(?=$|[-_.])", re.IGNORECASE)


def _model_param_billions(name):
    match = _PARAM_BILLIONS_RE.search(name or "")
    return float(match.group(1)) if match else 0.0


def _backend_name(device_id):
    match = re.match(r"([A-Za-z]+)", device_id or "")
    return match.group(1).lower() if match else "gpu"


def parse_llama_devices(output):
    """解析 `llama-server --list-devices` 输出中的可用加速设备列表。"""
    if not output:
        return []
    lines = output.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().lower().startswith("available devices:"):
            lines = lines[idx + 1:]
            break
    devices = []
    for line in lines:
        match = _DEVICE_LINE.match(line)
        if not match:
            continue
        dev_id, raw_name, total_text, free_text = match.groups()
        name = raw_name.strip()
        backend = _backend_name(dev_id)
        is_software = backend in ("cpu", "rpc") or bool(_SOFTWARE_DEVICE_RE.search(name))
        is_discrete = not is_software and bool(_DISCRETE_GPU_RE.search(name))
        is_integrated = not is_software and not is_discrete and bool(_INTEGRATED_GPU_RE.search(name))
        devices.append({
            "id": dev_id,
            "backend": backend,
            "name": name,
            "totalMiB": int(total_text),
            "freeMiB": int(free_text) if free_text is not None else None,
            "isSoftware": is_software,
            "isDiscrete": is_discrete,
            "isIntegrated": is_integrated,
        })
    return devices


def _runtime_signature(binary_path):
    stat = binary_path.stat()
    extras = []
    parent = binary_path.parent
    for pattern in _GPU_BACKEND_GLOBS:
        for item in sorted(parent.glob(pattern)):
            try:
                st = item.stat()
                extras.append((item.name.lower(), st.st_mtime_ns, st.st_size))
            except OSError:
                continue
    return (str(binary_path.resolve()), stat.st_mtime_ns, stat.st_size, tuple(extras))


def probe_local_model_devices(binary, *, timeout_sec=5, runner=None, use_cache=True):
    """安全探测 llama-server 可用的 GPU 加速设备，失败时静默返回空列表。"""
    if not binary:
        return []
    path = Path(binary)
    signature = None
    if runner is None:
        try:
            stat = path.stat()
        except OSError:
            return []
        if not path.is_file() or stat.st_size <= 0:
            return []
        try:
            signature = _runtime_signature(path)
        except OSError:
            return []
        if use_cache:
            now = time.monotonic()
            with _DEVICE_CACHE_LOCK:
                cached = _DEVICE_CACHE.get(signature)
                if cached is not None and now - cached[0] < _DEVICE_CACHE_TTL_SEC:
                    return [dict(item) for item in cached[1]]
    run_fn = runner or subprocess.run
    try:
        completed = run_fn(
            [str(path), "--list-devices"],
            shell=False,
            creationflags=_NO_WINDOW,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    if getattr(completed, "returncode", 1) != 0:
        return []
    stdout = getattr(completed, "stdout", "") or ""
    stderr = getattr(completed, "stderr", "") or ""
    devices = parse_llama_devices(stdout) or parse_llama_devices(f"{stdout}\n{stderr}")
    if runner is None and signature is not None:
        with _DEVICE_CACHE_LOCK:
            _DEVICE_CACHE[signature] = (time.monotonic(), tuple(dict(item) for item in devices))
    return devices


def required_local_model_vram_mib(model_size_bytes=0):
    """估算将整个 GGUF 模型连同上下文缓存放入显存所需的最小空闲 MiB。"""
    model_mib = math.ceil(max(0, int(model_size_bytes or 0)) / (1024 * 1024))
    return max(_MIN_GPU_FREE_MIB, model_mib + _VRAM_HEADROOM_MIB)


def select_gpu_device(devices, model_size_bytes=0, *, env=None):
    """从已探测设备中选择最适合全层卸载的 GPU；不满足条件时返回 None（走纯 CPU）。"""
    environ = os.environ if env is None else env
    forced_ngl = str(environ.get("LONGYU_LLAMA_NGL", "")).strip()
    if forced_ngl == "0":
        return None
    forced_device = str(environ.get("LONGYU_LLAMA_DEVICE", "")).strip()
    if forced_device:
        lowered = forced_device.lower()
        if lowered in ("cpu", "none", "off", "0"):
            return None
        for dev in devices or ():
            if str(dev.get("id", "")).lower() == lowered:
                return dict(dev)
        return None
    if not devices:
        return None
    required = required_local_model_vram_mib(model_size_bytes)
    candidates = []
    for idx, dev in enumerate(devices):
        if dev.get("isSoftware"):
            continue
        total_mib = int(dev.get("totalMiB") or 0)
        free_mib = dev.get("freeMiB")
        if free_mib is not None:
            if int(free_mib) < required:
                continue
            usable = int(free_mib)
        else:
            if total_mib < required + _UNKNOWN_FREE_EXTRA_MIB:
                continue
            usable = total_mib
        tier = 2 if dev.get("isDiscrete") else (0 if dev.get("isIntegrated") else 1)
        candidates.append(((tier, usable, total_mib, -idx), dev))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return dict(candidates[0][1])


def _acceleration_label(selected_device):
    if selected_device:
        return f"GPU ({selected_device['name']})"
    return "纯 CPU"


def _root(base_dir):
    if base_dir is not None:
        return Path(base_dir).absolute()
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


def _model_file(path):
    return path.suffix.lower() == ".gguf" and not path.name.lower().startswith("mmproj") and path.is_file()


def detect_local_model_environment(base_dir=None, runtime_path=None, models_dir=None, *,
                                   probe_devices=False, force_probe=False):
    """检查磁盘和 PATH；当 probe_devices=True 时额外安全探测可用 GPU 加速设备。"""
    root = _root(base_dir)
    directory = root / (models_dir or "models")
    binary = None
    candidates = (runtime_path, os.environ.get("LONGYU_LLAMA_SERVER"), root / "runtime/llama-server.exe")
    for candidate in chain(candidates, map(shutil.which, ("llama-server.exe", "llama-server"))):
        if candidate and isinstance(candidate, (str, os.PathLike)):
            path = root / os.fspath(candidate).strip('"')
            if path.is_file() and (path.suffix.lower() == ".exe" if _WINDOWS else os.access(path, os.X_OK)):
                binary = str(path.resolve())
                break
    models = []
    try:
        for path in directory.iterdir():
            try:
                if _model_file(path):
                    models.append({"name": path.name, "path": str(path.resolve()), "sizeBytes": path.stat().st_size,
                                   "isFinetuned": "longyu" in path.name.lower()})
            except OSError:
                continue
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError:
        return {"available": False, "runtimePath": binary, "modelsDir": str(directory), "models": [],
                "defaultModelPath": None, "defaultModelName": None, "reason": "无法读取模型目录，请检查目录权限。"}
    models.sort(key=lambda m: (not m["isFinetuned"], -_model_param_billions(m["name"]), m["name"].casefold(), m["name"]))
    missing = []
    if not binary:
        missing.append("未找到 llama-server，请将离线模型运行时放入 runtime 目录。")
    if not models:
        missing.append("未找到语言模型，请将 GGUF 文件放入 models 目录。")
    default = models[0] if models else {}
    result = {"available": bool(binary and models), "runtimePath": binary, "modelsDir": str(directory),
              "models": models, "defaultModelPath": default.get("path"), "defaultModelName": default.get("name"),
              "reason": "".join(missing)}
    if probe_devices:
        devices = probe_local_model_devices(binary, use_cache=not force_probe) if binary else []
        selected = select_gpu_device(devices, default.get("sizeBytes", 0)) if binary else None
        result["gpuDevices"] = devices
        result["selectedDevice"] = selected
        result["acceleration"] = "gpu" if selected else "cpu"
        result["accelerationLabel"] = _acceleration_label(selected) if binary else ""
    return result


def _port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _remaining(deadline, event):
    _check_cancel(event)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProviderError("timeout", _TIMEOUT)
    return remaining


class _Cancellation:
    def __init__(self, caller, shutdown):
        self.caller = caller
        self.shutdown = shutdown

    def is_set(self):
        return self.shutdown.is_set() or (self.caller is not None and self.caller.is_set())


class LocalLlamaRuntime:
    """同一实例串行使用一个模型，切换时等上一份译稿完成，再回收进程。"""

    def __init__(self, base_dir=None, runtime_path=None, models_dir=None, *,
                 popen_fn=None, opener_fn=None, probe_fn=None):
        self.base_dir = base_dir
        self.runtime_path = runtime_path
        self.models_dir = models_dir
        self._popen = popen_fn
        self._open = opener_fn
        self._probe = probe_fn
        self._use = threading.Lock()
        self._state = threading.Lock()
        self._shutdown = threading.Event()
        self._child = self._loaded = self._url = self._active_device = None
        self._gpu_failed = set()

    @property
    def active_acceleration(self):
        dev = self._active_device
        if dev:
            return {"mode": "gpu", "device": dev["id"], "deviceName": dev["name"], "backend": dev.get("backend", "gpu")}
        return {"mode": "cpu", "device": None, "deviceName": "CPU", "backend": "cpu"}

    def _clear(self):
        if self._child is not None:
            _kill_tree(self._child, _WINDOWS, _NO_WINDOW)
            atexit.unregister(self.stop)
        self._child = self._loaded = self._url = self._active_device = None

    def stop(self):
        """中断正在加载、推理或排队的请求，清理进程树；此后可重新启动。"""
        with self._state:
            generation = self._shutdown
            generation.set()
        with self._use:
            if generation is self._shutdown:
                self._clear()
                self._gpu_failed.clear()
                with self._state:
                    self._shutdown = threading.Event()

    def _healthy(self, deadline, event):
        guard = _SocketGuard()
        open_request = self._open or _opener(guard, local_only=True)
        req = request.Request(self._url + "/health")

        def probe():
            try:
                with closing(open_request(req, timeout=min(.5, _remaining(deadline, event)))) as response:
                    return response.status == 200 and json.loads(response.read()).get("status") == "ok"
            except error.HTTPError as exc:
                exc.close()
            except (OSError, ValueError, AttributeError):
                pass
            return False

        return _await_io(probe, deadline, event, _TIMEOUT, guard.stop)

    def _select_device(self, binary, model, *, force_cpu=False):
        if force_cpu or (binary, model) in self._gpu_failed:
            return None
        try:
            model_size = Path(model).stat().st_size
        except OSError:
            model_size = 0
        try:
            devices = (self._probe or probe_local_model_devices)(binary)
        except Exception:
            devices = []
        return select_gpu_device(devices, model_size)

    def _start(self, binary, model, deadline, event, *, force_cpu=False):
        if not force_cpu and self._loaded == (binary, model) and self._child is not None and self._child.poll() is None:
            return
        self._clear()
        threads = max(1, min(8, os.process_cpu_count() or 1))
        gpu_device = self._select_device(binary, model, force_cpu=force_cpu)
        plans = [(gpu_device, True), (None, True), (None, False)] if gpu_device else [(None, True), (None, False)]
        for target_device, budget in plans:
            _remaining(deadline, event)
            port = _port()
            args = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port)]
            if target_device is not None:
                args.extend(("--device", target_device["id"], "-ngl", "99"))
            else:
                args.extend(("-ngl", "0"))
            args.extend(("-c", "4096", "-t", str(threads)))
            if budget:
                args.extend(("--reasoning-budget", "0"))
            launched = time.monotonic()
            try:
                self._child = (self._popen or subprocess.Popen)(
                    args, shell=False, creationflags=_NO_WINDOW, start_new_session=not _WINDOWS,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                atexit.register(self.stop)
            except (OSError, ValueError, subprocess.SubprocessError):
                raise ProviderError("upstream", "无法启动 llama-server，请检查离线模型运行时及其配套文件。") from None
            self._url = f"http://127.0.0.1:{port}"
            try:
                while (code := self._child.poll()) is None:
                    if self._healthy(deadline, event) and self._child.poll() is None:
                        self._loaded = (binary, model)
                        self._active_device = target_device
                        return
                    time.sleep(min(.05, _remaining(deadline, event)))
                if target_device is not None:
                    # GPU 驱动或显存异常导致加载失败时，自动降级为纯 CPU 重试。
                    self._gpu_failed.add((binary, model))
                    continue
                if not budget or time.monotonic() - launched > 5:
                    raise ProviderError("upstream", f"llama-server 加载失败，退出码为 {code}。")
                # 老版本遇到未知命令行选项会立即退出。仅对此情况去掉推理预算重试一次。
            finally:
                if self._loaded is None:
                    self._clear()

    def complete(self, messages, *, model_path=None, timeout_sec=120, cancel_event=None,
                 base_dir=None, runtime_path=None, models_dir=None):
        _timeout(timeout_sec)
        deadline = time.monotonic() + timeout_sec
        with self._state:
            event = _Cancellation(cancel_event, self._shutdown)
        while not self._use.acquire(timeout=min(.025, _remaining(deadline, event))):
            pass
        try:
            _remaining(deadline, event)
            base = self.base_dir if base_dir is None else base_dir
            env = detect_local_model_environment(base, runtime_path or self.runtime_path, models_dir or self.models_dir)
            path = model_path or env["defaultModelPath"]
            if not env["runtimePath"] or not path:
                raise ProviderError("config", env["reason"])
            if not isinstance(path, (str, os.PathLike)):
                raise ProviderError("config", "GGUF 模型路径须为文件路径。")
            model = Path(path)
            if not model.is_absolute():
                model = (Path(env["modelsDir"]) if model.parent == Path(".") else _root(base)) / model
            if not _model_file(model):
                raise ProviderError("config", "选定的 GGUF 语言模型不存在或是视觉投影文件。")
            resolved_model = str(model.resolve())
            body = {"model": model.name, "messages": messages, "temperature": 0.25, "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False}}
            self._start(env["runtimePath"], resolved_model, deadline, event)
            try:
                reply = _chat_completion(self._url + "/v1/chat/completions", body, _remaining(deadline, event),
                                         deadline, event, opener_fn=self._open, local_only=True)
            except ProviderError:
                if (self._active_device is not None and self._child is not None and self._child.poll() is not None
                        and not event.is_set() and deadline - time.monotonic() > 0):
                    # GPU 推理期间若进程异常退出，自动回退至纯 CPU 并重试当前请求一次。
                    self._gpu_failed.add((env["runtimePath"], resolved_model))
                    self._start(env["runtimePath"], resolved_model, deadline, event, force_cpu=True)
                    reply = _chat_completion(self._url + "/v1/chat/completions", body, _remaining(deadline, event),
                                             deadline, event, opener_fn=self._open, local_only=True)
                else:
                    raise
            return reply, model.name
        finally:
            self._use.release()


# 共享实例只创建锁；首次翻译才分配端口、启动进程并加载模型。
_RUNTIME = LocalLlamaRuntime()


def get_local_model_runtime():
    return _RUNTIME


def build_local_model_messages(text, local_draft, custom_rules=None):
    """用已解析方向和风格的本地译稿构造小模型提示词。"""
    messages = translation_messages(text, local_draft, custom_rules, compact=True)
    if local_draft["direction"] == "to_plain":
        conditions = "\n".join(
            point for point in local_draft["keyPoints"]
            if point.startswith(("如果", "若", "除非", "只有", "仅当")) and point in local_draft["originalText"]
        )
        if 0 < len(conditions) <= 400:
            messages[1]["content"] = (
                f"待核对的原文要点（条件连同结果保留）\n{conditions}\n\n" + messages[1]["content"]
            )
    return messages


def translate_with_local_model(text, *, style="plain", aggressiveness="standard", direction="to_plain",
                               custom_rules=None, model_path=None, timeout_sec=120, fallback_result=None,
                               cancel_event=None, runtime=None, base_dir=None, runtime_path=None, models_dir=None):
    started = time.monotonic()
    _check_cancel(cancel_event)
    _check_selection(style, direction)
    _timeout(timeout_sec)
    local = translation_draft(text, style, aggressiveness, custom_rules, direction, fallback_result)
    messages = build_local_model_messages(text, local, custom_rules)
    host = runtime if runtime is not None else get_local_model_runtime()
    raw, model = host.complete(messages, model_path=model_path, timeout_sec=timeout_sec, cancel_event=cancel_event,
                               base_dir=base_dir, runtime_path=runtime_path, models_dir=models_dir)
    _check_cancel(cancel_event)
    try:
        result = parse_ai_translation_response(raw, text, style, "local_model", local, direction,
                                               custom_rules=custom_rules, require_translation=True)
    except ValueError as exc:
        raise ProviderError("upstream", str(exc)) from None
    meta = {"provider": "local_model", "model": model, "durationMs": round((time.monotonic() - started) * 1000)}
    accel = getattr(host, "active_acceleration", None)
    if isinstance(accel, dict):
        meta["acceleration"] = accel.get("mode", "cpu")
        if accel.get("device"):
            meta["device"] = accel["device"]
            meta["deviceName"] = accel.get("deviceName", "")
    result["meta"] = meta
    _check_cancel(cancel_event)
    return result
