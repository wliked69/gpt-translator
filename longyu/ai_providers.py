"""原生桌面引擎调度、本机 Codex 和兼容聊天补全接口。"""

from contextlib import suppress
from functools import partial
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from urllib import parse

from .engine import analyze_and_translate
from .local_model import translate_with_local_model
from .patterns import _compile
from .provider_io import ProviderError, _await_io, _chat_completion, _check_cancel, _check_selection, _kill_tree, _timeout
from .prompts import parse_ai_translation_response, translation_draft, translation_messages


ALLOWED_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
DEFAULT_MODEL = "gpt-6.2-sol"
_MODEL = _compile(r"[a-zA-Z0-9._-]{1,64}")
_VERSION_PART = _compile(r"([0-9]+)")
_WINDOWS = os.name == "nt"
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if _WINDOWS else 0
_POPEN_TYPE = subprocess.Popen
_UNAVAILABLE = "未找到可用的 Codex CLI，请安装 Codex 或将 CODEX_BIN 指向本机可执行文件。"
_TEXT_ONLY = "【运行约束】这是一个纯文本翻译任务。禁止读取文件、禁止调用任何工具或执行任何命令，请直接输出最终的合法 JSON 对象。"


def _valid_model(model):
    return isinstance(model, str) and _MODEL.fullmatch(model) is not None


def _models(path):
    try:
        cache = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        cache = {}
    entries = cache.get("models") if isinstance(cache, dict) else None
    models = {}
    for item in entries if isinstance(entries, list) else ():
        if not isinstance(item, dict) or not _valid_model(slug := item.get("slug")) or slug in models:
            continue
        levels = item.get("supported_reasoning_levels", item.get("efforts"))
        supported = [v.get("effort") if isinstance(v, dict) else v for v in levels] if isinstance(levels, list) else []
        efforts = [v for v in ALLOWED_EFFORTS if v in supported] or list(ALLOWED_EFFORTS)
        default = item.get("default_reasoning_level", item.get("default_reasoning_effort", item.get("defaultEffort")))
        name = item.get("display_name", item.get("displayName"))
        models[slug] = {"slug": slug, "displayName": name if isinstance(name, str) and name.strip() else slug,
                        "defaultEffort": default if default in efforts else efforts[0], "efforts": efforts}
    return list(models.values()) or [{"slug": DEFAULT_MODEL, "displayName": "GPT-6.2-Sol",
                                      "defaultEffort": "low", "efforts": list(ALLOWED_EFFORTS)}]


def _executable(path):
    try:
        return path.is_file() and (_WINDOWS or os.access(path, os.X_OK))
    except (OSError, ValueError):
        return False


def _native_at(candidate):
    if not isinstance(candidate, (str, os.PathLike)) or not candidate:
        return None
    path = Path(os.fspath(candidate).strip('"')).absolute()
    if not _executable(path):
        return None
    if not _WINDOWS or path.suffix.lower() == ".exe":
        return str(path)
    if path.suffix.lower() not in (".cmd", ".bat", ".ps1") and path.name.lower() != "codex":
        return None
    # 跳过需要命令解释器的启动脚本，直接使用同一安装包中的原生程序。
    directory = path.parent
    scope = (directory.parent if directory.name == ".bin" else directory / "node_modules") / "@openai"
    arm = platform.machine().lower() in ("aarch64", "arm64")
    package = "codex-win32-" + ("arm64" if arm else "x64")
    suffix = Path("vendor", ("aarch64" if arm else "x86_64") + "-pc-windows-msvc", "codex", "codex.exe")
    for native in (directory / "codex.exe", scope / "codex/node_modules/@openai" / package / suffix,
                   scope / package / suffix, scope / "codex" / suffix):
        if _executable(native):
            return str(native)
    return None


def _appx_location():
    command = ("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
               "(Get-AppxPackage -Name 'OpenAI.Codex' | Sort-Object Version -Descending | "
               "Select-Object -First 1).InstallLocation")
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                shell=False, creationflags=_NO_WINDOW, timeout=3, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            return result.stdout.decode("utf-8-sig").strip() or None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return None


_appx_lock = threading.Lock()
_appx_expires = 0.0
_appx_path = None


def _cached_appx_location():
    global _appx_expires, _appx_path
    with _appx_lock:
        if time.monotonic() >= _appx_expires:
            _appx_path = _appx_location()
            _appx_expires = time.monotonic() + 60
        return _appx_path


def _version_key(path):
    return tuple(int(part) if index % 2 else part.lower()
                 for index, part in enumerate(_VERSION_PART.split(path.name)))


def _find_binary(explicit, env, appx_locator):
    for candidate in (explicit, env.get("CODEX_BIN")):
        if file := _native_at(candidate):
            return file
    names = ("codex.exe", "codex.cmd", "codex") if _WINDOWS else ("codex", "codex.exe")
    for directory in dict.fromkeys(env.get("PATH", env.get("Path", "")).split(os.pathsep)):
        if directory:
            for name in names:
                if file := _native_at(Path(directory.strip('"')) / name):
                    return file
    if _WINDOWS:
        store = Path(env.get("ProgramFiles") or r"C:\Program Files", "WindowsApps")
        try:
            packages = sorted(store.glob("OpenAI.Codex*"), key=_version_key, reverse=True)
            for package in packages:
                if file := _native_at(package / "app/resources/codex.exe"):
                    return file
        except OSError:
            pass
    locate = appx_locator if appx_locator is not None else (_cached_appx_location if _WINDOWS else None)
    if locate:
        try:
            location = locate()
            if isinstance(location, (str, os.PathLike)) and (path := os.fspath(location).strip()):
                return _native_at(Path(path, "app/resources/codex.exe"))
        except Exception:
            # 包查询失败时仍返回完整的本地环境概要。
            pass
    return None


def detect_codex_environment(bin_path=None, models_cache_path=None, env=None, appx_locator=None):
    env = os.environ if env is None else env
    cache = Path(models_cache_path) if models_cache_path is not None else (
        Path(env.get("USERPROFILE") or Path.home()) / ".codex/models_cache.json")
    models = _models(cache)
    binary = _find_binary(bin_path, env, appx_locator)
    preferred = next((m["slug"] for m in models if m["slug"] == DEFAULT_MODEL), models[0]["slug"])
    result = {"available": bool(binary), "binPath": binary, "models": models,
              "defaultModel": preferred, "defaultEffort": "medium"}
    if not binary:
        result["reason"] = _UNAVAILABLE
    return result


def _cleanup_dir(directory):
    # Windows 在进程树终止后仍可能短暂占用工作目录。
    for attempt in range(11):
        try:
            if attempt:
                time.sleep(0.05)
            shutil.rmtree(directory)
            return
        except FileNotFoundError:
            return
        except OSError:
            continue
        except Exception:
            # 清理失败时保留翻译结果或原始异常。
            return


def _codex_exchange(child, prompt):
    if not isinstance(child, _POPEN_TYPE):
        # 注入的进程适配器通过标准的 communicate 接口交换数据。
        stdout, _ = child.communicate(input=prompt)
        return stdout

    # Popen.communicate 会吞掉输入管道提前关闭的异常。分别收发两个管道，
    # 避免长输入与大量输出互相阻塞，也能区分成功与只收到了半份原文。
    input_failed = False

    def send():
        nonlocal input_failed
        try:
            with child.stdin as stream:
                stream.write(prompt)
        except (OSError, ValueError):
            input_failed = True

    writer = threading.Thread(target=send, daemon=True)
    writer.start()
    with child.stdout as stream:
        output = stream.read()
    child.wait()
    writer.join()
    if input_failed and child.returncode == 0:
        raise ProviderError("upstream", "未能将完整的待翻译文字写入 Codex。")
    return output


def translate_with_codex(text, *, style="plain", aggressiveness="standard", custom_rules=None, direction="to_plain", model=None,
                         effort="medium", timeout_sec=120, fallback_result=None, cancel_event=None, bin_path=None,
                         popen_fn=None, env_detector=None):
    started = time.monotonic()
    _check_cancel(cancel_event)
    _check_selection(style, direction)
    if model is not None and not _valid_model(model):
        raise ProviderError("config", "Codex 模型名称须为 1 至 64 个字母、数字、点、下划线或连字符。")
    if effort not in ALLOWED_EFFORTS:
        raise ProviderError("config", "Codex 推理强度无效，可选值为 " + "、".join(ALLOWED_EFFORTS) + "。")
    _timeout(timeout_sec)
    deadline = started + timeout_sec
    timeout_message = "本机 Codex 翻译超时。"
    try:
        script = _WINDOWS and bin_path and (Path(bin_path).name.lower() == "codex"
                                             or Path(bin_path).suffix.lower() in (".cmd", ".bat", ".ps1"))
        if not bin_path or model is None or script:
            detect = env_detector or partial(detect_codex_environment, bin_path=bin_path)
            environment = _await_io(detect, deadline, cancel_event, timeout_message)
            if not bin_path or script:
                bin_path = environment["binPath"]
            if model is None:
                model = environment["defaultModel"]
        if not bin_path:
            raise ProviderError("config", _UNAVAILABLE)
        if not _valid_model(model):
            raise ProviderError("config", "Codex 环境返回的模型名称无效。")
        binary = os.fspath(bin_path)
        if "/" in binary or "\\" in binary:
            binary = os.path.abspath(binary)
        local = translation_draft(text, style, aggressiveness, custom_rules, direction, fallback_result)
        system, user = translation_messages(text, local, custom_rules)
        prompt = "\n\n".join((system["content"], user["content"], _TEXT_ONLY)).encode("utf-8")
        directory = tempfile.mkdtemp(prefix="longyu-codex-")
        try:
            output = Path(directory, "result.json")
            args = [binary, "exec", "--ignore-user-config", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
                    "-c", 'approval_policy="never"', "-s", "read-only", "--skip-git-repo-check",
                    "--ephemeral", "-o", str(output), "-"]
            _check_cancel(cancel_event)
            try:
                child = (popen_fn or subprocess.Popen)(
                    args, cwd=directory, shell=False, creationflags=_NO_WINDOW, start_new_session=not _WINDOWS,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except (ValueError, OSError, subprocess.SubprocessError):
                raise ProviderError("upstream", "无法启动 Codex CLI，请检查程序路径和执行权限。") from None
            try:
                stdout = _await_io(lambda: _codex_exchange(child, prompt), deadline, cancel_event, timeout_message)
                if child.returncode != 0:
                    code = child.returncode
                    message = f"Codex 进程以退出码 {code} 结束。" if type(code) is int else "Codex 进程意外终止。"
                    raise ProviderError("upstream", message)
            finally:
                if child.poll() is None:
                    _kill_tree(child, _WINDOWS, _NO_WINDOW)
                if isinstance(child, _POPEN_TYPE):
                    # 启动和写入之间取消时，也要回收尚未交给工作线程的管道。
                    for stream in (child.stdin, child.stdout):
                        with suppress(OSError):
                            stream.close()
            try:
                raw = output.read_text(encoding="utf-8-sig")
            except FileNotFoundError:
                raw = ""
            if not raw.strip():
                raw = stdout.decode("utf-8-sig") if isinstance(stdout, bytes) else stdout
        finally:
            _cleanup_dir(directory)
    except ProviderError:
        raise
    except Exception:
        raise ProviderError("upstream", "无法准备或读取 Codex 的翻译结果。") from None
    _check_cancel(cancel_event)
    result = parse_ai_translation_response(raw, text, style, "codex", local, direction, custom_rules=custom_rules)
    result["meta"] = {"provider": "codex", "model": model, "effort": effort, "durationMs": _elapsed(started)}
    _check_cancel(cancel_event)
    return result


def _completion_url(base_url):
    try:
        if not isinstance(base_url, str) or any(ord(c) < 32 or c == "\\" for c in base_url):
            raise ValueError
        url = parse.urlsplit(base_url.strip())
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.password is not None or any(c.isspace() for c in url.netloc)):
            raise ValueError
        host = url.hostname.encode("idna").decode("ascii")
        authority = f"[{host}]" if ":" in host else host
        if url.port is not None:
            authority += f":{url.port}"
        path = url.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        safe = "/%:@!$&'()*+,;=-._~"
        return parse.urlunsplit((url.scheme, authority, parse.quote(path, safe=safe),
                                 parse.quote(url.query, safe=safe + "?"), ""))
    except (ValueError, UnicodeError):
        raise ProviderError("config", "接口地址须为有效的 HTTP 或 HTTPS 网址，请通过 API 密钥字段提供凭据。") from None


def translate_with_llm(text, *, base_url, api_key="", model, style="plain", aggressiveness="standard",
                       custom_rules=None, direction="to_plain", timeout_sec=45, fallback_result=None, cancel_event=None, opener_fn=None):
    started = time.monotonic()
    _check_cancel(cancel_event)
    _check_selection(style, direction)
    endpoint = _completion_url(base_url)
    if not isinstance(model, str) or not model.strip() or len(model) > 128:
        raise ProviderError("config", "模型名称须为 1 至 128 个字符的非空文字。")
    if not isinstance(api_key, str) or "\r" in api_key or "\n" in api_key:
        raise ProviderError("config", "API 密钥须为单行文字。")
    _timeout(timeout_sec)
    model = model.strip()
    local = translation_draft(text, style, aggressiveness, custom_rules, direction, fallback_result)
    body = {"model": model, "temperature": 0.3, "messages": translation_messages(text, local, custom_rules)}
    message = _chat_completion(endpoint, body, timeout_sec, started + timeout_sec, cancel_event,
                               api_key=api_key, opener_fn=opener_fn)
    result = parse_ai_translation_response(message, text, style, "openai-compatible", local, direction, custom_rules=custom_rules)
    result["meta"] = {"provider": "openai-compatible", "model": model, "durationMs": _elapsed(started)}
    _check_cancel(cancel_event)
    return result


def _elapsed(started):
    return round((time.monotonic() - started) * 1000)


def translate_request(text, *, style="plain", aggressiveness="standard", mode="local", custom_rules=None, direction="to_plain",
                      codex_options=None, llm_options=None, local_model_options=None, fallback_to_local=True, cancel_event=None,
                      codex_runner=None, llm_runner=None, local_model_runner=None):
    started = time.monotonic()
    _check_cancel(cancel_event)
    if not isinstance(text, str) or len(text) > 50000:
        raise ProviderError("config", "原文须为不超过 50000 个字符的文字。")
    if mode not in ("local", "local_model", "codex", "llm"):
        raise ProviderError("config", "翻译模式须为 local、local_model、codex 或 llm。")
    _check_selection(style, direction)
    if type(fallback_to_local) is not bool:
        raise ProviderError("config", "本地降级开关须为布尔值。")
    local = analyze_and_translate(text, style, aggressiveness, custom_rules, direction)
    _check_cancel(cancel_event)
    if mode == "local" or not text.strip():
        return dict(local, meta={"provider": "local", "durationMs": _elapsed(started)})
    options = {"codex": codex_options, "llm": llm_options, "local_model": local_model_options}[mode]
    options = {} if options is None else options
    common = dict(style=local["style"], aggressiveness=local["aggressiveness"], custom_rules=custom_rules,
                  direction=local["direction"], fallback_result=local, cancel_event=cancel_event)
    try:
        if not isinstance(options, dict):
            raise ProviderError("config", "翻译引擎配置须为字典。")
        if mode == "codex":
            config = {k: options[k] for k in ("model", "effort", "timeout_sec") if k in options}
            result = (codex_runner or translate_with_codex)(text, **common, **config)
        elif mode == "local_model":
            config = {k: options[k] for k in ("model_path", "runtime_path", "models_dir", "base_dir", "timeout_sec",
                                              "compute_device", "on_stream", "temperature", "seed",
                                              "presence_penalty", "max_tokens")
                      if k in options}
            result = (local_model_runner or translate_with_local_model)(text, **common, **config)
        else:
            config = {"base_url": options.get("base_url"), "model": options.get("model")}
            config.update({k: options[k] for k in ("api_key", "timeout_sec") if k in options})
            result = (llm_runner or translate_with_llm)(text, **common, **config)
        _check_cancel(cancel_event)
        return result
    except ProviderError as exc:
        if exc.code == "cancelled":
            raise ProviderError("cancelled", "翻译已取消。") from None
        message = str(exc)
        key = options.get("api_key") if isinstance(options, dict) else None
        if isinstance(key, str) and key:
            message = message.replace(key, "〔密钥已隐藏〕")
        failure = ProviderError(exc.code, message)
    except TimeoutError:
        failure = ProviderError("timeout", "等待翻译引擎回复超时。")
    except Exception:
        failure = ProviderError("upstream", "翻译引擎未能完成请求，请检查服务是否可用。")
    _check_cancel(cancel_event)
    if not fallback_to_local:
        raise failure
    name = {"codex": "本机 Codex", "llm": "兼容接口", "local_model": "内置小模型"}[mode]
    return dict(local, fallbackUsed=True, warnings=[*local["warnings"], f"{name}翻译失败，已降级使用本地译文。{failure}"],
                meta={"provider": "local", "requestedProvider": mode, "fallbackReason": str(failure),
                      "durationMs": _elapsed(started)})
