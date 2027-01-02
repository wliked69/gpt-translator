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

from .prompts import parse_ai_translation_response, strip_thinking, translation_draft, translation_messages
from .provider_io import (ProviderError, _SocketGuard, _await_io, _chat_completion_stream, _check_cancel,
                          _check_selection, _kill_tree, _opener, _timeout)


_WINDOWS = os.name == "nt"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_TIMEOUT = "等待内置小模型加载或生成译文超时。"
_DEVICE_CACHE_TTL_SEC = 30.0
_MIN_GPU_FREE_MIB = 1024
_MIN_PARTIAL_GPU_FREE_MIB = 1536
_VRAM_HEADROOM_MIB = 768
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
_GPU_BACKEND_GLOBS = ("ggml-vulkan.*", "ggml-cuda.*", "ggml-hip.*", "ggml-rocm.*", "ggml-sycl.*", "ggml-metal.*")
_PARAM_BILLIONS_RE = re.compile(r"(?:^|[-_.])(\d+(?:\.\d+)?)b(?=$|[-_.])", re.IGNORECASE)
_BACKEND_PRIORITY = {"cuda": 3, "rocm": 3, "hip": 3, "metal": 2, "sycl": 2, "vulkan": 1}
_BACKEND_LABELS = {
    "cuda": "CUDA",
    "rocm": "ROCm",
    "hip": "ROCm",
    "vulkan": "Vulkan",
    "sycl": "SYCL",
    "metal": "Metal",
    "cpu": "CPU",
}


def _model_param_billions(name):
    match = _PARAM_BILLIONS_RE.search(name or "")
    return float(match.group(1)) if match else 0.0


def _backend_name(device_id):
    match = re.match(r"([A-Za-z]+)", device_id or "")
    return match.group(1).lower() if match else "gpu"


def _backend_group(backend):
    lowered = str(backend or "").strip().lower()
    if lowered in ("rocm", "hip"):
        return "rocm"
    if lowered in ("cuda", "vulkan", "sycl", "metal", "cpu"):
        return lowered
    if lowered.startswith(("rocm", "hip")):
        return "rocm"
    if lowered.startswith("cuda"):
        return "cuda"
    if lowered.startswith("vulkan"):
        return "vulkan"
    return lowered or "gpu"


def _backend_label(backend):
    group = _backend_group(backend)
    return _BACKEND_LABELS.get(group, "GPU")


def _backend_priority(backend):
    return _BACKEND_PRIORITY.get(_backend_group(backend), 1)


def _device_key(dev):
    group = dev.get("backendGroup") or _backend_group(dev.get("backend") or dev.get("id"))
    return f"{group}::{dev.get('id', '')}"


def detect_system_gpu_drivers():
    """纯只读检查操作系统是否具备 CUDA / ROCm(HIP) 驱动库。"""
    cuda_driver = False
    rocm_driver = False
    if _WINDOWS:
        sys32 = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
        with suppress_oserror():
            cuda_driver = (sys32 / "nvcuda.dll").is_file()
        with suppress_oserror():
            rocm_driver = any(sys32.glob("amdhip64*.dll")) or Path(r"C:\Program Files\AMD\ROCm").is_dir()
    else:
        with suppress_oserror():
            cuda_driver = Path("/dev/nvidia0").exists() or Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").is_file()
        with suppress_oserror():
            rocm_driver = Path("/dev/kfd").exists() or Path("/opt/rocm").is_dir()
    return {"cudaDriver": cuda_driver, "rocmDriver": rocm_driver}


class suppress_oserror:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return exc_type is not None and issubclass(exc_type, OSError)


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
        group = _backend_group(backend)
        is_software = backend in ("cpu", "rpc") or bool(_SOFTWARE_DEVICE_RE.search(name))
        is_discrete = not is_software and bool(_DISCRETE_GPU_RE.search(name))
        is_integrated = not is_software and not is_discrete and bool(_INTEGRATED_GPU_RE.search(name))
        devices.append({
            "id": dev_id,
            "backend": backend,
            "backendGroup": group,
            "backendLabel": _backend_label(group),
            "deviceKey": f"{group}::{dev_id}",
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


def probe_local_model_devices(binary, *, timeout_sec=15, runner=None, use_cache=True):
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
    """估算将整个 GGUF 模型连同量化 KV 缓存放入显存所需的最小空闲 MiB。"""
    model_mib = math.ceil(max(0, int(model_size_bytes or 0)) / (1024 * 1024))
    return max(_MIN_GPU_FREE_MIB, model_mib + _VRAM_HEADROOM_MIB)


def _estimate_partial_ngl(usable_mib, model_mib):
    """当显存不足以全层卸载时，按空闲显存估算安全可卸载层数；收益太低时返回 0。"""
    if model_mib <= 0 or usable_mib < _MIN_PARTIAL_GPU_FREE_MIB:
        return 0
    available_for_weights = usable_mib - _VRAM_HEADROOM_MIB
    if available_for_weights < 512:
        return 0
    est_total_layers = 36 if model_mib >= 6000 else 32
    ratio = min(1.0, available_for_weights / model_mib)
    ngl = int(est_total_layers * ratio * 0.88)
    if ngl < 4:
        return 0
    return min(est_total_layers - 2, ngl)


def _normalize_device(dev):
    item = dict(dev)
    backend = item.get("backend") or _backend_name(item.get("id", ""))
    group = item.get("backendGroup") or _backend_group(backend)
    item["backend"] = backend
    item["backendGroup"] = group
    item["backendLabel"] = item.get("backendLabel") or _backend_label(group)
    item["deviceKey"] = item.get("deviceKey") or f"{group}::{item.get('id', '')}"
    return item


def _evaluate_gpu_candidate(dev, model_mib, required_full, *, forced_ngl=None, allow_forced_fallback=False):
    if dev.get("isSoftware"):
        return None
    total_mib = int(dev.get("totalMiB") or 0)
    free_mib = dev.get("freeMiB")
    if free_mib is not None:
        usable = int(free_mib)
        full_ok = usable >= required_full
    else:
        usable = total_mib
        full_ok = total_mib >= required_full + _UNKNOWN_FREE_EXTRA_MIB

    if forced_ngl is not None:
        if usable < _MIN_GPU_FREE_MIB and not allow_forced_fallback:
            return None
        ngl = forced_ngl
        offload_mode = "partial" if ngl < 99 else "full"
        offload_tier = 1 if offload_mode == "full" else 0
    elif full_ok:
        ngl = 99
        offload_mode = "full"
        offload_tier = 1
    else:
        effective_usable = usable if free_mib is not None else max(0, total_mib - _UNKNOWN_FREE_EXTRA_MIB)
        ngl = _estimate_partial_ngl(effective_usable, model_mib)
        if ngl <= 0:
            if not allow_forced_fallback:
                return None
            ngl = 99 if total_mib >= required_full else max(4, int(usable / max(1, model_mib) * 24)) if usable >= _MIN_GPU_FREE_MIB else 99
            offload_mode = "partial" if ngl < 99 else "full"
            offload_tier = 0
        else:
            offload_mode = "partial"
            offload_tier = 0

    chosen = _normalize_device(dev)
    chosen["ngl"] = ngl
    chosen["offloadMode"] = offload_mode
    gpu_tier = 2 if chosen.get("isDiscrete") else (0 if chosen.get("isIntegrated") else 1)
    b_prio = _backend_priority(chosen.get("backendGroup"))
    return ((gpu_tier, b_prio, offload_tier, usable, total_mib), chosen)


def _match_requested_device(dev, target_lower):
    norm = _normalize_device(dev)
    key = norm["deviceKey"].lower()
    dev_id = str(norm.get("id", "")).lower()
    group = norm["backendGroup"].lower()
    backend = str(norm.get("backend", "")).lower()
    if target_lower in (key, dev_id):
        return 2
    if target_lower in ("cuda", "rocm", "hip", "vulkan", "sycl", "metal"):
        wanted_group = _backend_group(target_lower)
        if group == wanted_group or backend == target_lower:
            return 1
    return 0


def select_gpu_fallback_chain(devices, model_size_bytes=0, *, compute_device="auto", env=None):
    """按 CUDA/ROCm > Vulkan 优先级与用户自选设备返回有序 GPU 尝试链；纯 CPU 返回空列表。"""
    environ = os.environ if env is None else env
    forced_ngl_raw = str(environ.get("LONGYU_LLAMA_NGL", "")).strip()
    if forced_ngl_raw == "0":
        return []
    forced_ngl = int(forced_ngl_raw) if forced_ngl_raw.isdigit() and int(forced_ngl_raw) > 0 else None
    env_device = str(environ.get("LONGYU_LLAMA_DEVICE", "")).strip()
    requested = env_device or str(compute_device or "auto").strip()
    lowered = requested.lower()
    if lowered in ("cpu", "none", "off", "0"):
        return []
    if not devices:
        return []

    model_mib = math.ceil(max(0, int(model_size_bytes or 0)) / (1024 * 1024))
    required_full = required_local_model_vram_mib(model_size_bytes)

    auto_scored = []
    for idx, dev in enumerate(devices):
        evaluated = _evaluate_gpu_candidate(dev, model_mib, required_full, forced_ngl=forced_ngl)
        if evaluated is not None:
            score, chosen = evaluated
            auto_scored.append(((*score, -idx), chosen))
    auto_scored.sort(key=lambda item: item[0], reverse=True)
    auto_chain = [item[1] for item in auto_scored]

    if not lowered or lowered == "auto":
        return auto_chain

    # 明确指定设备或后端时，将匹配项置顶；若环境变量指定了不存在的设备 ID 则严格返回空列表。
    exact_hits = []
    group_hits = []
    for idx, dev in enumerate(devices):
        if dev.get("isSoftware"):
            continue
        match_kind = _match_requested_device(dev, lowered)
        if not match_kind:
            continue
        evaluated = _evaluate_gpu_candidate(
            dev, model_mib, required_full,
            forced_ngl=forced_ngl,
            allow_forced_fallback=(match_kind == 2),
        )
        if evaluated is not None:
            score, chosen = evaluated
            (exact_hits if match_kind == 2 else group_hits).append(((*score, -idx), chosen))

    primary_hits = exact_hits or group_hits
    if not primary_hits:
        return [] if env_device else auto_chain

    primary_hits.sort(key=lambda item: item[0], reverse=True)
    chain_list = []
    seen = set()
    for _score, dev in primary_hits:
        key = dev["deviceKey"].lower()
        if key not in seen:
            seen.add(key)
            chain_list.append(dev)
    for dev in auto_chain:
        key = dev["deviceKey"].lower()
        if key not in seen:
            seen.add(key)
            chain_list.append(dev)
    return chain_list


def select_gpu_device(devices, model_size_bytes=0, *, compute_device="auto", env=None):
    """选择首选 GPU（自动优先 CUDA/ROCm，检测不到自动退回 Vulkan；全不可用返回 None 走纯 CPU）。"""
    chain_list = select_gpu_fallback_chain(devices, model_size_bytes, compute_device=compute_device, env=env)
    return dict(chain_list[0]) if chain_list else None


def format_device_option(device, model_size_bytes=0):
    """格式化设置界面计算设备下拉项文案。"""
    norm = _normalize_device(device)
    model_mib = math.ceil(max(0, int(model_size_bytes or 0)) / (1024 * 1024))
    required_full = required_local_model_vram_mib(model_size_bytes)
    evaluated = _evaluate_gpu_candidate(norm, model_mib, required_full)
    mem_mib = norm.get("freeMiB") if norm.get("freeMiB") is not None else norm.get("totalMiB")
    mem_part = f"空闲 {mem_mib / 1024:.1f} GB" if norm.get("freeMiB") is not None else f"显存 {mem_mib / 1024:.1f} GB"
    if evaluated is not None:
        offload = evaluated[1]
        mode_part = f"部分 {offload['ngl']} 层" if offload["offloadMode"] == "partial" else "全层"
    else:
        mode_part = "显存偏小"
    return f"{norm['backendLabel']} · {norm['name']}（{mode_part} · {mem_part}）"


def _acceleration_label(selected_device):
    if selected_device:
        norm = _normalize_device(selected_device)
        tag = norm["backendLabel"]
        if norm.get("offloadMode") == "partial":
            return f"{tag} 部分加速 {norm.get('ngl', 0)} 层 ({norm['name']})"
        return f"{tag} ({norm['name']})"
    return "纯 CPU"


def _root(base_dir):
    if base_dir is not None:
        return Path(base_dir).absolute()
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


def _model_file(path):
    return path.suffix.lower() == ".gguf" and not path.name.lower().startswith("mmproj") and path.is_file()


def _is_valid_binary(path):
    return path.is_file() and (path.suffix.lower() == ".exe" if _WINDOWS else os.access(path, os.X_OK))


def discover_local_model_runtimes(base_dir=None, runtime_path=None):
    """按优先级发现所有可用 llama-server 运行时（支持 runtime/cuda、runtime/rocm、runtime/vulkan 及主目录）。"""
    root = _root(base_dir)
    exe_name = "llama-server.exe" if _WINDOWS else "llama-server"
    raw_candidates = [
        runtime_path,
        os.environ.get("LONGYU_LLAMA_SERVER"),
        root / "runtime" / "cuda" / exe_name,
        root / "runtime" / "rocm" / exe_name,
        root / "runtime" / "hip" / exe_name,
        root / "runtime" / exe_name,
        root / "runtime" / "vulkan" / exe_name,
    ]
    raw_candidates.extend(map(shutil.which, ("llama-server.exe", "llama-server")))
    found = []
    seen = set()
    for candidate in raw_candidates:
        if not candidate or not isinstance(candidate, (str, os.PathLike)):
            continue
        path = root / os.fspath(candidate).strip('"')
        with suppress_oserror():
            if _is_valid_binary(path):
                resolved = str(path.resolve())
                key = resolved.lower() if _WINDOWS else resolved
                if key not in seen:
                    seen.add(key)
                    found.append(resolved)
    return found


def _installed_backends_for_runtimes(runtimes):
    backends = []
    seen = set()
    for bin_path in runtimes:
        parent = Path(bin_path).parent
        folder = parent.name.lower()
        for hint, group in (("cuda", "cuda"), ("rocm", "rocm"), ("hip", "rocm"), ("vulkan", "vulkan")):
            if folder == hint and group not in seen:
                seen.add(group)
                backends.append(group)
        for pattern, group in (("ggml-cuda.*", "cuda"), ("ggml-hip.*", "rocm"),
                               ("ggml-rocm.*", "rocm"), ("ggml-vulkan.*", "vulkan")):
            with suppress_oserror():
                if any(parent.glob(pattern)) and group not in seen:
                    seen.add(group)
                    backends.append(group)
    return backends


def probe_all_local_model_devices(runtimes, *, timeout_sec=15, use_cache=True, probe_fn=None):
    """跨多个运行时目录聚合探测 CUDA / ROCm / Vulkan 可用设备，绑定各自 runtimePath 并按优先级排序。"""
    probe = probe_fn or probe_local_model_devices
    aggregated = []
    seen = set()
    for idx, bin_path in enumerate(runtimes or ()):
        if probe_fn is not None:
            raw_list = probe(bin_path)
        else:
            raw_list = probe(bin_path, timeout_sec=timeout_sec, use_cache=use_cache)
        for dev in raw_list or ():
            norm = _normalize_device(dev)
            norm.setdefault("runtimePath", bin_path)
            key = norm["deviceKey"].lower()
            if key in seen:
                continue
            seen.add(key)
            aggregated.append((idx, norm))

    def _sort_key(pair):
        idx, d = pair
        gpu_tier = 2 if d.get("isDiscrete") else (0 if d.get("isIntegrated") else 1)
        b_prio = _backend_priority(d.get("backendGroup"))
        usable = int(d.get("freeMiB") if d.get("freeMiB") is not None else (d.get("totalMiB") or 0))
        return (not d.get("isSoftware", False), gpu_tier, b_prio, usable, -idx)

    aggregated.sort(key=_sort_key, reverse=True)
    return [d for _, d in aggregated]


def detect_local_model_environment(base_dir=None, runtime_path=None, models_dir=None, *,
                                   probe_devices=False, force_probe=False, compute_device="auto"):
    """检查磁盘和 PATH；当 probe_devices=True 时自动探测 CUDA / ROCm / Vulkan 全部可用计算设备。"""
    root = _root(base_dir)
    directory = root / (models_dir or "models")
    runtime_root = root / "runtime"
    runtimes = discover_local_model_runtimes(base_dir, runtime_path)
    # 显式指定了 runtime_path 或环境变量时严格优先使用它；否则主运行时优先选用 runtime/llama-server.exe
    explicit = bool(runtime_path or os.environ.get("LONGYU_LLAMA_SERVER"))
    if explicit:
        binary = runtimes[0] if runtimes else None
    else:
        default_main = str((runtime_root / ("llama-server.exe" if _WINDOWS else "llama-server")).resolve())
        binary = next((r for r in runtimes if (r.lower() == default_main.lower() if _WINDOWS else r == default_main)),
                      runtimes[0] if runtimes else None)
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
        return {"available": False, "runtimePath": binary, "runtimeDir": str(runtime_root), "runtimes": runtimes,
                "modelsDir": str(directory), "models": [], "defaultModelPath": None, "defaultModelName": None,
                "reason": "无法读取模型目录，请检查目录权限。"}
    models.sort(key=lambda m: (not m["isFinetuned"], -_model_param_billions(m["name"]), m["name"].casefold(), m["name"]))
    missing = []
    if not binary:
        missing.append("未找到 llama-server，请将离线模型运行时放入 runtime 目录。")
    if not models:
        missing.append("未找到语言模型，请将 GGUF 文件放入 models 目录。")
    default = models[0] if models else {}
    installed_backends = _installed_backends_for_runtimes(runtimes)
    result = {
        "available": bool(binary and models),
        "runtimePath": binary,
        "runtimeDir": str(runtime_root),
        "runtimes": runtimes,
        "installedBackends": installed_backends,
        "modelsDir": str(directory),
        "models": models,
        "defaultModelPath": default.get("path"),
        "defaultModelName": default.get("name"),
        "computeDevice": compute_device or "auto",
        "reason": "".join(missing),
    }
    if probe_devices:
        devices = probe_all_local_model_devices(runtimes, use_cache=not force_probe) if runtimes else []
        selected = select_gpu_device(devices, default.get("sizeBytes", 0), compute_device=compute_device) if runtimes else None
        result["gpuDevices"] = devices
        result["selectedDevice"] = selected
        result["systemDrivers"] = detect_system_gpu_drivers()
        result["acceleration"] = "gpu" if selected else "cpu"
        result["backend"] = selected["backendGroup"] if selected else "cpu"
        result["backendLabel"] = selected["backendLabel"] if selected else "CPU"
        result["accelerationLabel"] = _acceleration_label(selected) if runtimes else ""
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
        self._child = self._loaded = self._loaded_request = self._url = self._active_device = None
        self._failed_devices = set()
        self._last_stats = {}
        self._last_activity = 0.0

    @property
    def is_loaded(self):
        return self._child is not None and self._child.poll() is None and self._loaded is not None

    @property
    def last_activity(self):
        return self._last_activity

    @property
    def last_stats(self):
        return dict(self._last_stats)

    @property
    def active_acceleration(self):
        dev = self._active_device
        if dev:
            norm = _normalize_device(dev)
            return {
                "mode": "gpu",
                "device": norm["id"],
                "deviceKey": norm["deviceKey"],
                "deviceName": norm["name"],
                "backend": norm["backendGroup"],
                "backendLabel": norm["backendLabel"],
                "offloadMode": norm.get("offloadMode", "full"),
                "gpuLayers": int(norm.get("ngl", 99)),
            }
        return {
            "mode": "cpu",
            "device": None,
            "deviceKey": "cpu",
            "deviceName": "CPU",
            "backend": "cpu",
            "backendLabel": "CPU",
            "offloadMode": "cpu",
            "gpuLayers": 0,
        }

    def _clear(self):
        if self._child is not None:
            _kill_tree(self._child, _WINDOWS, _NO_WINDOW)
            atexit.unregister(self.stop)
        self._child = self._loaded = self._loaded_request = self._url = self._active_device = None

    def stop(self):
        """中断正在加载、推理或排队的请求，清理进程树；此后可重新启动。"""
        with self._state:
            generation = self._shutdown
            generation.set()
        with self._use:
            if generation is self._shutdown:
                self._clear()
                self._failed_devices.clear()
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

    def _select_device_chain(self, runtimes, default_binary, model, *, compute_device="auto", force_cpu=False):
        if force_cpu:
            return []
        try:
            model_size = Path(model).stat().st_size
        except OSError:
            model_size = 0
        try:
            probe_targets = runtimes or ([default_binary] if default_binary else [])
            devices = probe_all_local_model_devices(probe_targets, probe_fn=self._probe)
        except Exception:
            devices = []
        chain_list = select_gpu_fallback_chain(devices, model_size, compute_device=compute_device)
        filtered = []
        for dev in chain_list:
            dev_bin = dev.get("runtimePath") or default_binary
            if (dev_bin, model, dev["id"]) in self._failed_devices:
                continue
            item = dict(dev)
            item["runtimePath"] = dev_bin
            filtered.append(item)
        return filtered

    def _start(self, default_binary, runtimes, model, deadline, event, *, compute_device="auto", force_cpu=False):
        req_sig = (
            tuple(runtimes),
            model,
            str(compute_device or "auto").strip().lower(),
            str(os.environ.get("LONGYU_LLAMA_DEVICE", "")).strip().lower(),
            str(os.environ.get("LONGYU_LLAMA_NGL", "")).strip(),
        )
        active_failed = (
            self._active_device is not None
            and self._loaded is not None
            and (self._loaded[0], model, self._active_device["id"]) in self._failed_devices
        )
        if (not force_cpu and self._loaded is not None and self._loaded_request == req_sig
                and not active_failed and self._child is not None and self._child.poll() is None):
            return
        gpu_chain = self._select_device_chain(
            runtimes, default_binary, model, compute_device=compute_device, force_cpu=force_cpu
        )
        desired_binary = gpu_chain[0]["runtimePath"] if gpu_chain else default_binary
        desired_dev_key = gpu_chain[0]["deviceKey"] if gpu_chain else "cpu"
        if (not force_cpu and self._loaded == (desired_binary, model, desired_dev_key)
                and self._child is not None and self._child.poll() is None):
            self._loaded_request = req_sig
            return
        self._clear()
        threads = max(1, min(8, os.process_cpu_count() or 1))
        plans = []
        for dev in gpu_chain:
            dev_bin = dev.get("runtimePath") or default_binary
            plans.append((dev_bin, dev, True, True))
            plans.append((dev_bin, dev, False, True))
        plans.append((default_binary, None, True, True))
        plans.append((default_binary, None, False, False))

        failed_in_attempt = set()
        for idx, (target_binary, target_device, fast_flags, budget) in enumerate(plans):
            if target_device is not None:
                dev_sig = (target_binary, model, target_device["id"])
                if dev_sig in failed_in_attempt:
                    continue
            _remaining(deadline, event)
            port = _port()
            args = [target_binary, "-m", model, "--host", "127.0.0.1", "--port", str(port)]
            if target_device is not None:
                ngl = int(target_device.get("ngl", 99))
                args.extend(("--device", target_device["id"], "-ngl", str(ngl)))
            else:
                args.extend(("-ngl", "0"))
            args.extend(("-c", "4096", "-t", str(threads)))
            if fast_flags:
                args.extend(("-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"))
            if budget:
                args.extend(("--reasoning-budget", "0"))
            launched = time.monotonic()
            try:
                self._child = (self._popen or subprocess.Popen)(
                    args, shell=False, creationflags=_NO_WINDOW, start_new_session=not _WINDOWS,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                atexit.register(self.stop)
            except (OSError, ValueError, subprocess.SubprocessError):
                if target_device is not None:
                    self._failed_devices.add((target_binary, model, target_device["id"]))
                    failed_in_attempt.add((target_binary, model, target_device["id"]))
                    continue
                raise ProviderError("upstream", "无法启动 llama-server，请检查离线模型运行时及其配套文件。") from None
            self._url = f"http://127.0.0.1:{port}"
            try:
                while (code := self._child.poll()) is None:
                    if self._healthy(deadline, event) and self._child.poll() is None:
                        dev_key = target_device["deviceKey"] if target_device is not None else "cpu"
                        self._loaded = (target_binary, model, dev_key)
                        self._loaded_request = req_sig
                        self._active_device = target_device
                        self._last_activity = time.monotonic()
                        return
                    time.sleep(min(.05, _remaining(deadline, event)))
                elapsed = time.monotonic() - launched
                if target_device is not None:
                    # 若仅带高级优化参数时瞬间退出（老版本或驱动不支持），先退回同设备基础参数重试一次。
                    if fast_flags and elapsed <= 5:
                        continue
                    # 当前后端设备加载失败（例如 CUDA/ROCm 异常），拉黑该设备并自动退回链中下一设备（Vulkan → CPU）。
                    self._failed_devices.add((target_binary, model, target_device["id"]))
                    failed_in_attempt.add((target_binary, model, target_device["id"]))
                    continue
                if idx + 1 >= len(plans) or elapsed > 5:
                    raise ProviderError("upstream", f"llama-server 加载失败，退出码为 {code}。")
                # 老版本遇到未知命令行选项会立即退出。降级去掉新增优化选项重试一次。
            finally:
                if self._loaded is None:
                    self._clear()

    def complete(self, messages, *, model_path=None, timeout_sec=120, cancel_event=None,
                 base_dir=None, runtime_path=None, models_dir=None, compute_device="auto",
                 on_stream=None, temperature=None, seed=None, presence_penalty=None, max_tokens=1024):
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
            runtimes = env.get("runtimes") or [env["runtimePath"]]
            temp = 0.25 if temperature is None else float(temperature)
            body = {
                "model": model.name,
                "messages": messages,
                "temperature": temp,
                "top_k": 40,
                "top_p": 0.9,
                "min_p": 0.05,
                "max_tokens": max(64, int(max_tokens or 1024)),
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if seed is not None:
                body["seed"] = int(seed)
            if presence_penalty is not None:
                body["presence_penalty"] = float(presence_penalty)
            if on_stream is not None:
                body["stream"] = True

            def make_stream_cb():
                if on_stream is None:
                    return None
                raw_parts = []
                state = {"last_emit": 0.0, "last_sent": ""}

                def _handle(piece):
                    raw_parts.append(piece)
                    joined = "".join(raw_parts)
                    visible = strip_thinking(joined) if "<" in joined else joined.lstrip()
                    now = time.monotonic()
                    if visible and visible != state["last_sent"] and (now - state["last_emit"] >= 0.035 or not state["last_sent"]):
                        state["last_emit"] = now
                        state["last_sent"] = visible
                        on_stream(visible)

                return _handle

            self._start(env["runtimePath"], runtimes, resolved_model, deadline, event, compute_device=compute_device)
            self._last_stats = {}
            while True:
                try:
                    reply, stats = _chat_completion_stream(
                        self._url + "/v1/chat/completions", body, _remaining(deadline, event),
                        deadline, event, opener_fn=self._open, local_only=True, on_chunk=make_stream_cb(),
                    )
                    break
                except ProviderError:
                    if (self._active_device is not None and self._child is not None and self._child.poll() is not None
                            and not event.is_set() and deadline - time.monotonic() > 0):
                        # GPU 推理期间进程崩溃：拉黑当前后端设备，优先自动退回 Vulkan 重试，最终退回纯 CPU。
                        bad_bin = self._loaded[0] if self._loaded else env["runtimePath"]
                        self._failed_devices.add((bad_bin, resolved_model, self._active_device["id"]))
                        self._start(env["runtimePath"], runtimes, resolved_model, deadline, event,
                                    compute_device=compute_device)
                    else:
                        raise
            self._last_stats = stats
            self._last_activity = time.monotonic()
            return reply, model.name
        finally:
            self._use.release()


# 共享实例只创建锁；首次翻译才分配端口、启动进程并加载模型。
_RUNTIME = LocalLlamaRuntime()


def get_local_model_runtime():
    return _RUNTIME


_ACADEMIC_PSEUDO_CONDITION_RE = re.compile(
    r"^(?:若仅就|如果仅就|若从|如果从|若以|如果以|如果结合|若结合|若单看|如果单看|若单凭|如果单凭)|"
    r"仅就.{0,24}(?:而言|而论|来说)|尚不足以|不宜据此|个人主观|讨论范围|评价标准|单次(?:样本|体验|陈述|观察)|因果关系|过度外推"
)


def build_local_model_messages(text, local_draft, custom_rules=None):
    """用已解析方向和风格的本地译稿构造小模型提示词。"""
    effective = local_draft
    # 龙转人自动风格模式下统一还原完整自然直白人话，避免 >=260 字被误切为电报体(tldr)或锐评(sharp)
    if local_draft.get("direction") == "to_plain" and local_draft.get("requestedStyle") == "auto":
        effective = dict(local_draft, style="plain")
    messages = translation_messages(text, effective, custom_rules, compact=True)
    if effective["direction"] == "to_plain":
        conditions = "\n".join(
            point for point in effective["keyPoints"]
            if point.startswith(("如果", "若", "除非", "只有", "仅当"))
            and point in effective["originalText"]
            and not _ACADEMIC_PSEUDO_CONDITION_RE.search(point)
        )
        if 0 < len(conditions) <= 400:
            messages[1]["content"] = (
                f"待核对的原文要点（条件连同结果保留）\n{conditions}\n\n" + messages[1]["content"]
            )
    return messages


def _recommended_max_tokens(text, direction, aggressiveness):
    if len(text or "") >= 500:
        return 1024
    if direction == "to_dragon":
        return {"gentle": 512, "standard": 768, "ruthless": 1024}.get(aggressiveness, 768)
    return {"gentle": 640, "standard": 512, "ruthless": 384}.get(aggressiveness, 512)


def translate_with_local_model(text, *, style="plain", aggressiveness="standard", direction="to_plain",
                               custom_rules=None, model_path=None, timeout_sec=120, fallback_result=None,
                               cancel_event=None, runtime=None, base_dir=None, runtime_path=None, models_dir=None,
                               compute_device="auto", on_stream=None, temperature=None, seed=None,
                               presence_penalty=None, max_tokens=None):
    started = time.monotonic()
    _check_cancel(cancel_event)
    _check_selection(style, direction)
    _timeout(timeout_sec)
    local = translation_draft(text, style, aggressiveness, custom_rules, direction, fallback_result)
    messages = build_local_model_messages(text, local, custom_rules)
    host = runtime if runtime is not None else get_local_model_runtime()
    resolved_max_tokens = (
        int(max_tokens) if max_tokens is not None
        else _recommended_max_tokens(text, local["direction"], local["aggressiveness"])
    )
    raw, model = host.complete(
        messages, model_path=model_path, timeout_sec=timeout_sec, cancel_event=cancel_event,
        base_dir=base_dir, runtime_path=runtime_path, models_dir=models_dir, compute_device=compute_device,
        on_stream=on_stream, temperature=temperature, seed=seed,
        presence_penalty=presence_penalty, max_tokens=resolved_max_tokens,
    )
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
        if accel.get("backend"):
            meta["backend"] = accel["backend"]
        if accel.get("backendLabel"):
            meta["backendLabel"] = accel["backendLabel"]
        if accel.get("device"):
            meta["device"] = accel["device"]
            meta["deviceKey"] = accel.get("deviceKey", "")
            meta["deviceName"] = accel.get("deviceName", "")
        if accel.get("offloadMode"):
            meta["offloadMode"] = accel["offloadMode"]
        if accel.get("gpuLayers"):
            meta["gpuLayers"] = accel["gpuLayers"]
    stats = getattr(host, "last_stats", None)
    if isinstance(stats, dict) and stats:
        meta.update(stats)
    result["meta"] = meta
    _check_cancel(cancel_event)
    return result
