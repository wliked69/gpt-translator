"""本机进程和聊天补全共用的超时、取消与资源回收。"""

from contextlib import suppress
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from urllib import error, request

from .engine import DIRECTIONS, STYLES


class ProviderError(Exception):
    """可供界面直接展示的引擎错误。"""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _check_selection(style, direction):
    if direction not in DIRECTIONS:
        raise ProviderError("config", "翻译方向须为 auto、to_plain 或 to_dragon。")
    if style not in STYLES:
        raise ProviderError("config", "翻译风格须为 auto、plain、sharp 或 tldr。")


def _timeout(seconds):
    if type(seconds) not in (float, int) or not 0 < seconds <= 2_147_483.647:
        raise ProviderError("config", "超时时间须为大于零且不超过 2147483.647 的秒数。")


def _check_cancel(event):
    if event is not None and event.is_set():
        raise ProviderError("cancelled", "翻译已取消。")


def _await_io(operation, deadline, cancel_event, timeout_message, stop=None):
    """将阻塞的管道或网络读写放到工作线程，调用方持续检查取消和总时限。"""
    _check_cancel(cancel_event)
    if time.monotonic() >= deadline:
        raise ProviderError("timeout", timeout_message)
    done = threading.Event()
    result = failure = None

    def work():
        nonlocal result, failure
        try:
            result = operation()
        except Exception as exc:
            failure = exc
        finally:
            done.set()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            _check_cancel(cancel_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("timeout", timeout_message)
            if done.wait(min(remaining, 0.025)):
                _check_cancel(cancel_event)
                break
    except ProviderError:
        if stop is not None:
            stop()
        raise
    if failure is not None:
        raise failure
    return result


def _kill_tree(child, windows, creationflags):
    if child.poll() is None:
        pid = child.pid
        if type(pid) is int and pid > 0:
            if windows:
                taskkill = Path(os.environ.get("SystemRoot") or r"C:\Windows", "System32/taskkill.exe")
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run([str(taskkill), "/PID", str(pid), "/T", "/F"], shell=False,
                                   creationflags=creationflags, timeout=2, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                with suppress(OSError):
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
        if child.poll() is None:
            with suppress(OSError):
                child.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        child.wait(timeout=2)


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _SocketGuard:
    """在发送正文前登记连接，取消时唤醒正阻塞在响应头或正文上的读取。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.socket = None
        self.stopped = False

    def watch(self, sock):
        with self.lock:
            if not self.stopped:
                self.socket = sock
                return
        sock.close()
        raise ProviderError("cancelled", "兼容接口翻译已取消。")

    def stop(self):
        with self.lock:
            self.stopped = True
            sock = self.socket
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)


def _opener(guard, local_only=False):
    class WatchConnection:
        def connect(self):
            super().connect()
            guard.watch(self.sock)

    class HttpConnection(WatchConnection, http.client.HTTPConnection):
        pass

    class HttpsConnection(WatchConnection, http.client.HTTPSConnection):
        pass

    class HttpHandler(request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(HttpConnection, req)

    class HttpsHandler(request.HTTPSHandler):
        def __init__(self):
            # 由 HTTPSConnection 在实际建立安全连接时加载系统证书。
            request.AbstractHTTPHandler.__init__(self)

        def https_open(self, req):
            return self.do_open(HttpsConnection, req)

    handlers = [request.ProxyHandler({})] if local_only else []
    return request.build_opener(*handlers, _NoRedirect(), HttpHandler(), HttpsHandler()).open


def _status_error(status):
    if not isinstance(status, int) or isinstance(status, bool):
        return ProviderError("upstream", "上游接口未返回有效的 HTTP 状态码。")
    status = int(status)
    if status in (408, 504):
        return ProviderError("timeout", f"上游接口返回 {status}，等待模型回复超时。")
    messages = {
        401: "身份验证失败，请检查 API 密钥。", 403: "访问被拒绝，请检查密钥权限及模型访问权限。",
        404: "未找到接口或模型，请检查接口地址和模型名称。", 429: "请求受限，请检查额度或稍后重试。",
    }
    reason = "接口要求重定向，请直接填写最终地址。" if 300 <= status < 400 else "服务未能完成请求。"
    return ProviderError("upstream", f"上游接口返回 {status}，" + messages.get(status, reason))


def _message_text(data):
    try:
        content = data["choices"][0]["message"]["content"]
    except (TypeError, IndexError, KeyError):
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content if isinstance(content, list) else ():
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") in (None, "", "text", "output_text") and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "".join(parts)


def _delta_text(data):
    try:
        choice = data["choices"][0]
    except (TypeError, IndexError, KeyError):
        return "", None
    if not isinstance(choice, dict):
        return "", None
    finish = choice.get("finish_reason")
    delta = choice.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str):
            return content, finish
    return _message_text(data), finish


def _extract_timings(data):
    if not isinstance(data, dict):
        return {}
    timings = data.get("timings")
    if not isinstance(timings, dict):
        return {}
    out = {}
    for src, dst in (("predicted_per_second", "genTps"), ("prompt_per_second", "promptTps"),
                     ("predicted_n", "generatedTokens"), ("prompt_n", "promptTokens")):
        val = timings.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[dst] = round(float(val), 1) if "Tps" in dst else int(val)
    return out


def _chat_completion_stream(endpoint, body, timeout_sec, deadline, cancel_event, *,
                            api_key="", opener_fn=None, local_only=False, on_chunk=None):
    """兼容 SSE 流式与普通 JSON 响应的聊天补全请求，返回 (完整回复文本, timings 统计)。"""
    req = request.Request(endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8", "backslashreplace"), method="POST",
                          headers={"Content-Type": "application/json"})
    if api_key:
        req.add_unredirected_header("Authorization", "Bearer " + api_key)
    guard = _SocketGuard()
    timeout_message = "等待上游模型回复超时。"

    def _emit(piece):
        if piece and on_chunk is not None and not guard.stopped:
            with suppress(Exception):
                on_chunk(piece)

    def exchange():
        try:
            open_request = opener_fn or _opener(guard, local_only)
            response = open_request(req, timeout=timeout_sec)
            try:
                status = response.status
                if not isinstance(status, int) or not 200 <= status < 300:
                    raise _status_error(status)
                if guard.stopped:
                    raise ProviderError("cancelled", "兼容接口翻译已取消。")

                content_type = ""
                headers = getattr(response, "headers", None)
                if headers is not None and hasattr(headers, "get"):
                    content_type = str(headers.get("Content-Type") or "").lower()

                wants_stream = bool(body.get("stream"))
                is_sse = "text/event-stream" in content_type

                if wants_stream or is_sse:
                    first_line = response.readline()
                    if guard.stopped:
                        raise ProviderError("cancelled", "兼容接口翻译已取消。")
                    stripped_first = first_line.lstrip()
                    if is_sse or stripped_first.startswith((b"data:", b":", b"event:")):
                        parts = []
                        finish_reason = None
                        stats = {}
                        pending = [first_line]
                        while True:
                            if pending:
                                raw_line = pending.pop(0)
                            else:
                                raw_line = response.readline()
                            if not raw_line:
                                break
                            if guard.stopped:
                                raise ProviderError("cancelled", "兼容接口翻译已取消。")
                            line = raw_line.decode("utf-8", "replace").strip()
                            if not line or line.startswith(":") or not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload)
                            except (ValueError, RecursionError):
                                continue
                            piece, finish = _delta_text(chunk)
                            if finish:
                                finish_reason = finish
                            chunk_stats = _extract_timings(chunk)
                            if chunk_stats:
                                stats.update(chunk_stats)
                            if piece:
                                parts.append(piece)
                                _emit(piece)
                        message = "".join(parts)
                        if local_only and message and finish_reason == "length":
                            raise ProviderError("upstream", "内置小模型达到长度上限，译文未生成完整。")
                        return message, stats
                    raw = first_line + response.read()
                else:
                    raw = response.read()
            finally:
                response.close()
        except ProviderError:
            raise
        except error.HTTPError as exc:
            exc.close()
            raise _status_error(exc.code) from None
        except TimeoutError:
            raise ProviderError("timeout", timeout_message) from None
        except error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderError("timeout", timeout_message) from None
            raise ProviderError("upstream", "无法读取上游接口的回复，请检查网络和接口地址。") from None
        try:
            data = json.loads(raw)
            message = _message_text(data)
            stats = _extract_timings(data)
            if local_only and message and data["choices"][0].get("finish_reason") == "length":
                raise ProviderError("upstream", "内置小模型达到长度上限，译文未生成完整。")
            _emit(message)
            return message, stats
        except (ValueError, RecursionError, TypeError, IndexError, KeyError):
            raise ProviderError("upstream", "上游接口返回了无效的 JSON。") from None

    try:
        message, stats = _await_io(exchange, deadline, cancel_event, timeout_message, guard.stop)
    except ProviderError as exc:
        if api_key and api_key in str(exc):
            raise ProviderError(exc.code, "兼容接口调用失败，已隐藏包含密钥的诊断。") from None
        raise
    except Exception:
        raise ProviderError("upstream", "无法读取上游接口的回复，请检查网络和接口地址。") from None
    if not message.strip():
        raise ProviderError("upstream", "上游接口未返回可用的模型回复。")
    return message, stats


def _chat_completion(endpoint, body, timeout_sec, deadline, cancel_event, *, api_key="", opener_fn=None, local_only=False):
    message, _stats = _chat_completion_stream(
        endpoint, body, timeout_sec, deadline, cancel_event,
        api_key=api_key, opener_fn=opener_fn, local_only=local_only, on_chunk=None,
    )
    return message
