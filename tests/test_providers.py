"""引擎探测、进程和网络取消、降级与原子存储测试。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from longyu import ai_providers as providers, analyze_and_translate, local_model, storage
from longyu.local_model import (
    LocalLlamaRuntime, build_local_model_messages, detect_local_model_environment, get_local_model_runtime,
    parse_llama_devices, probe_local_model_devices, select_gpu_device, translate_with_local_model,
)
from longyu.prompts import translation_messages
from longyu.ai_providers import (
    ALLOWED_EFFORTS, DEFAULT_MODEL, ProviderError, detect_codex_environment,
    translate_request, translate_with_codex, translate_with_llm,
)


SOURCE = "感谢你的提问！周五交稿。"
DRAFT = '{"translatedText":"周五交终稿。"}'
KEY = "sk-仅供单元测试"
LOCAL_URL = "http://127.0.0.1:11434/v1"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ProviderCase(unittest.TestCase):
    def check_error(self, code, call, *args, **kwargs):
        with self.assertRaises(ProviderError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertRegex(str(caught.exception), "[一-龥]")
        return str(caught.exception)


class DirectoryCase(ProviderCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def binary(self, name):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        path.chmod(0o700)
        return str(path)


class DetectionTests(DirectoryCase):
    def setUp(self):
        super().setUp()
        self.env = {"ProgramFiles": str(self.directory), "USERPROFILE": str(self.directory), "PATH": ""}

    def test_路径优先级及失效后的下一候选(self):
        explicit = self.binary("指定/codex.exe")
        environment = self.binary("环境/codex.exe")
        on_path = self.binary("路径/codex.exe")
        self.env.update(CODEX_BIN=environment, PATH=str(Path(on_path).parent))
        self.assertEqual(detect_codex_environment(explicit, env=self.env)["binPath"], explicit)
        self.assertEqual(detect_codex_environment("不存在.exe", env=self.env)["binPath"], environment)
        self.assertEqual(detect_codex_environment(env=self.env)["binPath"], environment)
        del self.env["CODEX_BIN"]
        self.assertEqual(detect_codex_environment(env=self.env)["binPath"], on_path)

    def test_读取带字节序标记的模型缓存(self):
        cache = self.directory / ".codex/models_cache.json"
        cache.parent.mkdir()
        cache.write_text(json.dumps({"models": [
            {"slug": "其他模型无效"}, {"slug": "gpt-6.2-astra", "default_reasoning_level": "high", "efforts": ["high"]},
            {"slug": DEFAULT_MODEL, "display_name": "推荐模型", "default_reasoning_level": "low",
             "supported_reasoning_levels": [{"effort": "max"}, {"effort": "low"}, {"effort": "medium"}]},
            {"slug": DEFAULT_MODEL}, None]}), encoding="utf-8-sig")
        found = detect_codex_environment(self.binary("codex.exe"), env=self.env)
        self.assertTrue(found["available"])
        self.assertEqual((found["defaultModel"], found["defaultEffort"]), ("gpt-6.2-sol", "medium"))
        self.assertEqual([m["slug"] for m in found["models"]], ["gpt-6.2-astra", "gpt-6.2-sol"])
        self.assertEqual(found["models"][1], dict(slug=DEFAULT_MODEL, displayName="推荐模型", defaultEffort="low",
                                                 efforts=["low", "medium", "max"]))
        cache.write_text('{"models":[{"slug":"first-model"}]}', encoding="utf-8")
        self.assertEqual(detect_codex_environment(env=self.env, appx_locator=lambda: None)["defaultModel"], "first-model")

    def test_无程序或损坏缓存时的概要(self):
        cache = self.directory / "缓存.json"
        for content in (None, "{损坏", "[]", '{"models":{}}'):
            if content is not None:
                cache.write_text(content, encoding="utf-8")
            found = detect_codex_environment(models_cache_path=cache, env=self.env, appx_locator=lambda: None)
            self.assertFalse(found["available"])
            self.assertIsNone(found["binPath"])
            self.assertTrue(found["reason"])
            self.assertEqual((found["defaultEffort"], found["defaultModel"]), ("medium", DEFAULT_MODEL))
            self.assertEqual(found["models"][0]["displayName"], "GPT-6.2-Sol")
            self.assertEqual(tuple(found["models"][0]["efforts"]), ALLOWED_EFFORTS)

    def test_Appx查询逐次注入和失败回退(self):
        for name in ("第一版", "第二版"):
            path = self.binary(name + "/app/resources/codex.exe")
            found = detect_codex_environment(env=self.env, appx_locator=lambda: self.directory / name)
            self.assertEqual(found["binPath"], path)
        (self.directory / "空包/app/resources/codex.exe").mkdir(parents=True)
        for locate in (lambda: None, lambda: self.directory / "不存在", lambda: self.directory / "空包",
                       Mock(side_effect=OSError("包查询失败"))):
            self.assertFalse(detect_codex_environment(env=self.env, appx_locator=locate)["available"])

    def test_WindowsApps自然版本与脚本旁的原生程序(self):
        with patch.object(providers, "_WINDOWS", True):
            self.binary("WindowsApps/OpenAI.Codex_1.9_x64/app/resources/codex.exe")
            recent = self.binary("WindowsApps/OpenAI.Codex_1.10_x64/app/resources/codex.exe")
            (self.directory / "WindowsApps/OpenAI.Codex_1.11_x64/app/resources/codex.exe").mkdir(parents=True)
            self.assertEqual(detect_codex_environment(env=self.env)["binPath"], recent)
            wrapper = self.binary("npm/codex.cmd")
            native = self.binary("npm/node_modules/@openai/codex/vendor/x86_64-pc-windows-msvc/codex/codex.exe")
            self.env["PATH"] = str(Path(wrapper).parent)
            with patch.object(providers.platform, "machine", return_value="AMD64"):
                self.assertEqual(detect_codex_environment(env=self.env)["binPath"], native)

    def test_PowerShell回退隐藏窗口与三秒超时(self):
        package = self.directory / "包"
        exe = self.binary("包/app/resources/codex.exe")
        done = subprocess.CompletedProcess([], 0, stdout=str(package).encode("utf-8"))
        flag = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        with (patch.object(providers, "_WINDOWS", True), patch.object(providers, "_NO_WINDOW", flag),
              patch.object(providers, "_appx_expires", 0), patch.object(providers, "_appx_path", None),
              patch.object(subprocess, "run", return_value=done) as run):
            self.assertEqual(detect_codex_environment(env=self.env)["binPath"], exe)
            self.assertEqual(detect_codex_environment(env=self.env)["binPath"], exe)
            run.assert_called_once()
            args, kw = run.call_args
            self.assertEqual(args[0][0], "powershell.exe")
            self.assertIn("Get-AppxPackage -Name 'OpenAI.Codex'", args[0][-1])
            self.assertEqual((kw["timeout"], kw["creationflags"], kw["shell"]), (3, flag, False))

    def test_Appx并发失败同样缓存且六十秒过期(self):
        with (patch.object(providers, "_WINDOWS", True), patch.object(providers, "_appx_expires", 0),
              patch.object(providers, "_appx_path", None), patch.object(providers.time, "monotonic", return_value=100) as clock,
              patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("包查询", 3)) as run):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: detect_codex_environment(env=self.env), range(8)))
            self.assertFalse(any(e["available"] for e in results))
            run.assert_called_once()
            clock.return_value = 159.9
            detect_codex_environment(env=self.env)
            run.assert_called_once()
            clock.return_value = 160
            detect_codex_environment(env=self.env)
            self.assertEqual(run.call_count, 2)


class CodexProcess:
    """提供与桥接器交互的进程管道，同时记录参数及临时文件。"""

    def __init__(self, args, options, handle):
        self.args, self.options, self.handle = args, options, handle
        self.output = Path(args[-2])
        self.pid = None
        self.returncode = None
        self.killed = threading.Event()

    def communicate(self, input):
        self.prompt = input.decode("utf-8")
        code, data = self.handle(self)
        self.returncode = code
        return data.encode("utf-8"), None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        if self.returncode is None:
            self.killed.wait(timeout)
        return self.returncode

    def kill(self):
        self.returncode = -1
        self.killed.set()


class CodexTests(ProviderCase):
    def setUp(self):
        self.runs = []

    def translate(self, handle, text=SOURCE, **options):
        def launch(args, **kw):
            process = CodexProcess(args, kw, handle)
            self.runs.append(process)
            return process
        return translate_with_codex(text, **({"bin_path": "codex.exe", "model": DEFAULT_MODEL,
                                              "popen_fn": launch} | options))

    def test_直接调用自动和反向的完整提示词(self):
        for direction in ("auto", "to_dragon"):
            def handle(proc):
                prompt = proc.prompt
                self.assertIn("职场高情商", prompt)
                self.assertIn("逐字引用龙语译文", prompt)
                self.assertIn('"direction":"to_dragon"', prompt)
                proc.output.write_text("谢谢你的分享。周五16点交稿。", encoding="utf-8")
                return 0, ""
            result = self.translate(handle, text="周五16点交稿。", direction=direction, style="auto")
            self.assertEqual((result["requestedDirection"], result["direction"], result["style"]), (direction, "to_dragon", "tldr"))
            self.assertEqual(result["highlights"][0]["text"], "谢谢你的分享")

    def test_严格参数隐藏窗口标准输入和输出文件优先(self):
        def handle(proc):
            proc.output.write_text(DRAFT, encoding="utf-8-sig")
            return 0, "别的内容。"
        result = self.translate(handle, style="sharp", aggressiveness="gentle", effort="max",
                                custom_rules=[{"pattern": "交稿", "replacement": "交终稿"}])
        proc, = self.runs
        self.assertEqual(proc.args, ["codex.exe", "exec", "--ignore-user-config", "-m", DEFAULT_MODEL, "-c",
                                     'model_reasoning_effort="max"', "-c", 'approval_policy="never"', "-s", "read-only",
                                     "--skip-git-repo-check", "--ephemeral", "-o", str(proc.output), "-"])
        self.assertEqual(Path(proc.options["cwd"]), proc.output.parent)
        self.assertEqual((proc.options["creationflags"], proc.options["shell"]), (NO_WINDOW, False))
        for phrase in ("【运行约束】这是一个纯文本翻译任务。禁止读取文件、禁止调用任何工具或执行任何命令", SOURCE, "交终稿", "锐评嘴替", "温和去水"):
            self.assertIn(phrase, proc.prompt)
        self.assertEqual((result["engine"], result["translatedText"]), ("codex", "周五交终稿。"))
        self.assertEqual(result["meta"], dict(provider="codex", model=DEFAULT_MODEL, effort="max", durationMs=result["meta"]["durationMs"]))
        self.assertGreaterEqual(result["meta"]["durationMs"], 0)
        self.assertFalse(proc.output.parent.exists())

    def test_使用探测器默认模型与强度(self):
        detector = Mock(return_value={"binPath": "codex.exe", "defaultModel": "本机模型"})
        self.check_error("config", self.translate, lambda p: (0, DRAFT), model=None, env_detector=detector)
        detector.return_value["defaultModel"] = "first-model"
        result = self.translate(lambda p: (0, DRAFT), model=None, bin_path=None, env_detector=detector)
        self.assertEqual(result["meta"]["model"], "first-model")
        self.assertEqual(result["meta"]["effort"], "medium")
        detector.return_value["binPath"] = None
        self.check_error("config", self.translate, lambda p: (0, DRAFT), model=None, bin_path=None, env_detector=detector)

    def test_并发调用的独立目录和标准输出(self):
        def translate(index):
            def handle(proc):
                if index:
                    proc.output.write_text(" \r\n", encoding="utf-8")
                return 0, json.dumps({"translatedText": f"第{index}份译文。"})
            return self.translate(handle)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(translate, (0, 1)))
        self.assertEqual([r["translatedText"] for r in results], ["第0份译文。", "第1份译文。"])
        self.assertEqual(len({p.output for p in self.runs}), 2)
        self.assertTrue(all(not proc.output.parent.exists() for proc in self.runs))

    def test_模型力度和超时在启动前校验(self):
        for options in ({"model": "a --参数"}, {"model": "m\n"}, {"model": "x"*65}, {"model": 1},
                        {"effort": "错误"}, {"effort": []}, {"timeout_sec": 0}, {"timeout_sec": True},
                        {"timeout_sec": float("inf")}, {"timeout_sec": float("nan")}):
            self.check_error("config", self.translate, None, **options)
        self.assertEqual(self.runs, [])
        self.assertEqual(ALLOWED_EFFORTS, ("low", "medium", "high", "xhigh", "max", "ultra"))

    def test_非零退出不接受残留译文(self):
        def fail(proc):
            proc.output.write_text(DRAFT, encoding="utf-8")
            return 13, KEY
        self.assertIn("退出码 13", self.check_error("upstream", self.translate, fail))
        self.assertFalse(self.runs[0].output.parent.exists())

    def test_启动失败和管道异常清理(self):
        locations = []
        def fail(args, **kw):
            locations.append(Path(kw["cwd"]))
            raise OSError(KEY)
        self.check_error("upstream", self.translate, None, popen_fn=fail)
        self.check_error("upstream", self.translate, Mock(side_effect=BrokenPipeError(KEY)))
        self.assertFalse(locations[0].exists())
        self.assertFalse(self.runs[0].output.parent.exists())

    def test_超时清理临时文件(self):
        def stall(proc):
            proc.output.write_text("半份译稿", encoding="utf-8")
            proc.killed.wait(2)
            return -1, ""
        self.check_error("timeout", self.translate, stall, timeout_sec=0.1)
        self.assertTrue(self.runs[0].killed.is_set())
        self.assertFalse(self.runs[0].output.parent.exists())

    def test_取消终止进程及无黑窗清理树(self):
        cancel = threading.Event()
        def stall(proc):
            proc.pid = 12345
            cancel.set()
            proc.killed.wait(2)
            return -1, ""
        flag = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        with (patch.object(providers, "_WINDOWS", True), patch.object(providers, "_NO_WINDOW", flag),
              patch.object(subprocess, "run") as taskkill):
            self.check_error("cancelled", self.translate, stall, cancel_event=cancel)
            args, kw = taskkill.call_args
            self.assertEqual(Path(args[0][0]).name.lower(), "taskkill.exe")
            self.assertEqual(args[0][1:], ["/PID", "12345", "/T", "/F"])
            self.assertEqual((kw["creationflags"], kw["shell"]), (flag, False))
        self.assertTrue(self.runs[0].killed.is_set())
        self.assertFalse(self.runs[0].output.parent.exists())

    def test_已取消时不创建进程(self):
        event = threading.Event()
        event.set()
        self.check_error("cancelled", self.translate, None, cancel_event=event)
        self.assertFalse(self.runs)

    def test_取消时目录占用不覆盖取消异常(self):
        real_rmtree = shutil.rmtree
        for stays_locked in (False, True):
            with self.subTest(stays_locked=stays_locked), tempfile.TemporaryDirectory() as root:
                cancel = threading.Event()

                def stall(proc):
                    cancel.set()
                    proc.killed.wait(2)
                    return -1, ""

                def remove(path, **options):
                    if stays_locked or cleanup.call_count == 1:
                        raise PermissionError("工作目录仍被占用")
                    return real_rmtree(path, **options)

                with (patch.object(tempfile, "tempdir", root), patch.object(time, "sleep"),
                      patch.object(shutil, "rmtree", side_effect=remove) as cleanup):
                    self.check_error("cancelled", self.translate, stall, cancel_event=cancel)
                self.assertTrue(self.runs[-1].killed.is_set())
                self.assertEqual(cleanup.call_count, 11 if stays_locked else 2)
                self.assertEqual(self.runs[-1].output.parent.exists(), stays_locked)

    def test_真实子进程读取中文标准输入(self):
        code = ("import json,sys,pathlib\n"
                "prompt=sys.stdin.buffer.read().decode('utf-8')\n"
                "assert '🐉' in prompt and '禁止读取文件' in prompt\n"
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'translatedText':'真实进程完成。'}),encoding='utf-8')\n")
        locations = []
        def launch(args, **kw):
            locations.append(Path(args[-2]))
            return subprocess.Popen([sys.executable, "-B", "-c", code, args[-2]], **kw)
        result = self.translate(None, text="🐉核对账单。", popen_fn=launch)
        self.assertEqual(result["translatedText"], "真实进程完成。")
        self.assertFalse(locations[0].parent.exists())

    def test_真实子进程提前关闭输入不能返回假成功(self):
        locations = []
        code = ("import os,json\nos.close(0)\n"
                "print(json.dumps({'translatedText':'不完整的请求。'}))\n")
        def launch(args, **kw):
            locations.append(Path(kw["cwd"]))
            return subprocess.Popen([sys.executable, "-B", "-c", code], **kw)
        message = self.check_error("upstream", self.translate, None, text="校对" * 50000, popen_fn=launch)
        self.assertIn("写入", message)
        self.assertFalse(locations[0].exists())

    def test_真实子孙进程在取消时断开(self):
        cancel = threading.Event()
        # 孙进程向独立的匿名管道报到。子、孙都持有写端，两者都退出才能读到文件尾。
        grandchild = ("import pathlib,sys,time\n"
                      "sys.stderr.buffer.write(b'R');sys.stderr.buffer.flush()\n"
                      "stop=pathlib.Path(sys.argv[1])\n"
                      "while not stop.exists(): time.sleep(0.05)\n")
        parent = ("import subprocess,sys\n"
                  "subprocess.run([sys.executable,'-B','-c',sys.argv[1],sys.argv[2]],"
                  "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=sys.stderr,"
                  "creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))\n")
        locations = []
        with tempfile.TemporaryDirectory() as directory:
            stop = Path(directory, "收尾")
            read_fd, write_fd = os.pipe()
            with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb") as writer:
                def launch(args, **kw):
                    locations.append(Path(args[-2]))
                    kw["stderr"] = writer
                    try:
                        return subprocess.Popen([sys.executable, "-B", "-c", parent, grandchild, str(stop)], **kw)
                    finally:
                        writer.close()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    job = pool.submit(self.translate, None, popen_fn=launch, cancel_event=cancel, timeout_sec=30)
                    try:
                        self.assertEqual(pool.submit(reader.read, 1).result(timeout=10), b"R")
                        self.assertFalse(job.done())
                        cancel.set()
                        self.check_error("cancelled", job.result, timeout=10)
                        self.assertEqual(pool.submit(reader.read, 1).result(timeout=3), b"")
                    finally:
                        # 即使清理逻辑回归，解除孙进程等待，避免测试失败后留下进程。
                        stop.touch()
                        cancel.set()
                        writer.close()
        self.assertFalse(locations[0].parent.exists())


class Reply(io.BytesIO):
    def __init__(self, content=DRAFT, status=200):
        super().__init__(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        self.status = status


@contextmanager
def loopback(handle):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            handle(self, body)

        def do_GET(self):
            handle(self, b"")

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {"no_proxy": "*"}):
                yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(2)


class LlmTests(ProviderCase):
    def test_直接调用自动和反向及自定义译文证据(self):
        text = "周五16点确认。"
        rules = [{"pattern": "紫色对表", "replacement": "确认"}]
        for direction in ("auto", "to_dragon"):
            opener = Mock(return_value=Reply("<think>内部分析</think>我理解你的感受。周五16点紫色对表。"))
            result = translate_with_llm(text, base_url=LOCAL_URL, model="测试模型", opener_fn=opener,
                                        direction=direction, style="auto", custom_rules=rules)
            system, user = json.loads(opener.call_args.args[0].data)["messages"]
            self.assertIn("逐字引用龙语译文", system["content"])
            self.assertEqual(json.loads(user["content"].split("\n", 1)[1])["direction"], "to_dragon")
            self.assertEqual((result["requestedDirection"], result["requestedStyle"]), (direction, "auto"))
            self.assertNotIn("内部分析", result["translatedText"])
            hit = result["highlights"][-1]
            self.assertEqual((hit["ruleId"], result["translatedText"][hit["start"]:hit["end"]]), ("custom-1", "紫色对表"))

    def translate(self, opener=None, **options):
        return translate_with_llm(SOURCE, **({"base_url": LOCAL_URL, "model": "测试模型", "opener_fn": opener} | options))

    def test_补全地址去掉片段并保留查询(self):
        opener = Mock(return_value=Reply())
        result = self.translate(opener, base_url=LOCAL_URL + "/?version=1#片段", api_key=KEY, model=" 测试模型 ",
                                style="sharp", aggressiveness="gentle", timeout_sec=2.5,
                                custom_rules=[{"pattern": "交稿", "replacement": "交终稿"}])
        args, kw = opener.call_args
        req, = args
        self.assertEqual(req.full_url, LOCAL_URL + "/chat/completions?version=1")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer " + KEY)
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(kw["timeout"], 2.5)
        body = json.loads(req.data)
        self.assertEqual((body["temperature"], body["model"]), (0.3, "测试模型"))
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertIn("锐评嘴替", body["messages"][0]["content"])
        self.assertIn("温和去水", body["messages"][0]["content"])
        self.assertIn("交终稿", body["messages"][1]["content"])
        self.assertEqual(result["meta"]["provider"], "openai-compatible")
        self.assertEqual(result["translatedText"], "周五交终稿。")

    def test_本地空密钥完整路径和分段回复(self):
        pieces = [{"type": "text", "text": DRAFT[:11]}, {"type": "reasoning", "text": "分析过程"},
                  {"text": DRAFT[11:24]}, DRAFT[24:]]
        opener = Mock(return_value=Reply(pieces))
        result = self.translate(opener, base_url=LOCAL_URL + "/chat/completions/")
        req = opener.call_args.args[0]
        self.assertEqual(req.full_url, LOCAL_URL + "/chat/completions")
        self.assertIsNone(req.get_header("Authorization"))
        self.assertEqual(result["translatedText"], "周五交终稿。")

    def test_非法配置不发请求(self):
        opener = Mock()
        for config in ({"base_url": "file:///目录"}, {"base_url": "data:text/plain,x"}, {"base_url": "网址"},
                       {"base_url": "https://user:pass@model.invalid"}, {"base_url": "https://@host"},
                       {"base_url": "http://x:65536"}, {"base_url": "http://x\nhost"}, {"base_url": "http://"},
                       {"api_key": KEY + "\r\n新字段"}, {"model": None}, {"model": " "}, {"model": "甲"*129},
                       {"timeout_sec": -1}):
            self.check_error("config", self.translate, opener, **config)
        opener.assert_not_called()

    def test_按状态码报错且不读取上游正文(self):
        for status, fragment in ((401, "身份验证"), (403, "权限"), (404, "模型"), (429, "受限"), (500, "服务"), (503, "服务")):
            with self.subTest(status=status):
                response = Reply(KEY, status)
                response.read = Mock(side_effect=AssertionError("错误正文不应被读取"))
                message = self.check_error("upstream", self.translate, Mock(return_value=response), api_key=KEY)
                self.assertIn(str(status), message)
                self.assertIn(fragment, message)
                response.read.assert_not_called()
                self.assertTrue(response.closed)
        for status in (408, 504):
            error = HTTPError(LOCAL_URL, status, KEY, {}, io.BytesIO(KEY.encode()))
            self.check_error("timeout", self.translate, Mock(side_effect=error), api_key=KEY)
            self.assertTrue(error.fp.closed)

    def test_网络超时无效JSON缺失回复均脱敏(self):
        for exc, code in ((URLError(KEY), "upstream"), (TimeoutError(KEY), "timeout"), (URLError(TimeoutError(KEY)), "timeout")):
            self.check_error(code, self.translate, Mock(side_effect=exc), api_key=KEY)
        for body in (KEY, "{}", '{"choices":[]}', '{"choices":[{"message":{"content":[]}}]}'):
            response = io.BytesIO(body.encode("utf-8"))
            response.status = 200
            self.check_error("upstream", self.translate, Mock(return_value=response), api_key=KEY)

    def test_禁重定向不向第二个端点发送密钥(self):
        received = []
        def target(handler, body):
            received.append(handler.headers.get("Authorization"))
            handler.send_response(200)
            handler.end_headers()
        with loopback(target) as other:
            def redirect(handler, body):
                handler.send_response(302)
                handler.send_header("Location", other + "/redirected")
                handler.end_headers()
            with loopback(redirect) as first:
                message = self.check_error("upstream", self.translate, base_url=first, api_key="sk-unit-test")
                self.assertIn("302", message)
        self.assertEqual(received, [])

    def test_适配器异常回显密钥时也脱敏(self):
        opener = Mock(side_effect=ProviderError("upstream", "上游回显 " + KEY))
        self.check_error("upstream", self.translate, opener, api_key=KEY)

    def test_真实HTTP接收标准消息并返回译文(self):
        received = []
        def reply(handler, body):
            received.append((handler.path, handler.headers.get("Authorization"), json.loads(body)))
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(Reply().getvalue())
        with loopback(reply) as base:
            result = self.translate(base_url=base + "/v1")
        self.assertEqual(received[0][:2], ("/v1/chat/completions", None))
        self.assertEqual(received[0][2]["model"], "测试模型")
        self.assertEqual(result["translatedText"], "周五交终稿。")

    def test_等待响应头和读取正文均可取消或超时(self):
        for before_headers in (True, False):
            for code in ("cancelled", "timeout"):
                with self.subTest(before_headers=before_headers, code=code):
                    cancel, closed = threading.Event(), threading.Event()
                    def pending(handler, body):
                        if not before_headers:
                            handler.send_response(200)
                            handler.send_header("Content-Length", "200")
                            handler.end_headers()
                            handler.wfile.write(b"{")
                            handler.wfile.flush()
                        if code == "cancelled":
                            cancel.set()
                        handler.connection.settimeout(2)
                        if not handler.connection.recv(1):
                            closed.set()
                    with loopback(pending) as base:
                        self.check_error(code, self.translate, base_url=base, cancel_event=cancel,
                                         timeout_sec=2 if code == "cancelled" else 0.2)
                        self.assertTrue(closed.wait(2), "取消或超时后应断开上游连接")

    def test_注入的阻塞接口也可及时中断等待(self):
        release = threading.Event()
        def stalled(req, timeout):
            release.wait(3)
            return Reply()
        try:
            started = time.monotonic()
            self.check_error("timeout", self.translate, stalled, timeout_sec=0.04)
            self.assertLess(time.monotonic() - started, 1)
        finally:
            release.set()

    def test_开始前取消不发送请求(self):
        event, opener = threading.Event(), Mock()
        event.set()
        self.check_error("cancelled", self.translate, opener, cancel_event=event)
        opener.assert_not_called()


class LocalModelDetectionTests(DirectoryCase):
    def test_运行时路径优先级及模型排序(self):
        explicit = self.binary("指定/llama-server.exe")
        custom = self.binary("环境/llama-server.exe")
        builtin = self.binary("runtime/llama-server.exe")
        on_path = self.binary("路径/llama-server.exe")
        directory = self.directory / "models"
        directory.mkdir()
        for name in ("Z.gguf", "a.GGUF", "Longyu-B.gguf", "longyu-A.gguf", "MMProj-Longyu.gguf", "说明.txt"):
            (directory / name).write_bytes(b"1234")
        (directory / "子目录.gguf").mkdir()
        with patch.dict(os.environ, {"LONGYU_LLAMA_SERVER": custom, "PATH": str(Path(on_path).parent)}):
            for expected in (explicit, custom, builtin, on_path):
                info = detect_local_model_environment(self.directory, explicit)
                self.assertTrue(info["available"])
                self.assertEqual(info["runtimePath"], expected)
                Path(expected).unlink()
            self.assertFalse(detect_local_model_environment(self.directory)["available"])
        self.assertEqual([m["name"] for m in info["models"]], ["longyu-A.gguf", "Longyu-B.gguf", "a.GGUF", "Z.gguf"])
        self.assertEqual([m["isFinetuned"] for m in info["models"]], [True, True, False, False])
        self.assertTrue(all(m["sizeBytes"] == 4 for m in info["models"]))
        self.assertEqual((info["defaultModelName"], info["defaultModelPath"]), ("longyu-A.gguf", str(directory / "longyu-A.gguf")))

    def test_微调模型优先按参数规模降序默认选择(self):
        self.binary("runtime/llama-server.exe")
        for name in ("qwen3.5-4b-longyu-q4_k_m.gguf", "qwen3.5-9b-longyu-q4_k_m.gguf", "qwen3.5-14b-base.gguf"):
            self.binary(f"models/{name}")
        info = detect_local_model_environment(self.directory)
        self.assertEqual(
            [m["name"] for m in info["models"]],
            ["qwen3.5-9b-longyu-q4_k_m.gguf", "qwen3.5-4b-longyu-q4_k_m.gguf", "qwen3.5-14b-base.gguf"],
        )
        self.assertEqual(info["defaultModelName"], "qwen3.5-9b-longyu-q4_k_m.gguf")

    def test_打包根目录自定义模型目录和缺失说明(self):
        binary = self.binary("runtime/llama-server.exe")
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(self.directory / "龙语.exe")):
            env = detect_local_model_environment(models_dir="词库")
            self.assertFalse(env["available"])
            self.assertEqual(env["runtimePath"], binary)
            self.assertEqual(env["modelsDir"], str(self.directory / "词库"))
            self.assertIsNone(env["defaultModelPath"])
            self.assertIn("GGUF", env["reason"])
            self.binary("词库/Qwen.gguf")
            self.assertTrue(detect_local_model_environment(models_dir="词库")["available"])
        self.assertEqual(detect_local_model_environment()["modelsDir"], str(Path(__file__).resolve().parents[1] / "models"))

    def test_解析设备列表及独显核显软渲染选卡规则(self):
        sample = (
            "ggml_vulkan: Found 2 Vulkan devices:\n"
            "Available devices:\n"
            "  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)\n"
            "  Vulkan1: AMD Radeon(TM) Graphics (32148 MiB, 30541 MiB free)\n"
            "  Vulkan2: Microsoft Basic Render Driver (16384 MiB, 16000 MiB free)\n"
            "  RPC0: Remote Node (24576 MiB, 24000 MiB free)\n"
        )
        devices = parse_llama_devices(sample)
        self.assertEqual([d["id"] for d in devices], ["Vulkan0", "Vulkan1", "Vulkan2", "RPC0"])
        self.assertTrue(devices[0]["isDiscrete"] and not devices[0]["isIntegrated"])
        self.assertTrue(devices[1]["isIntegrated"] and not devices[1]["isDiscrete"])
        self.assertTrue(devices[2]["isSoftware"] and devices[3]["isSoftware"])

        model_4b = 2741241920
        picked = select_gpu_device(devices, model_4b, env={})
        self.assertEqual(picked["id"], "Vulkan0")
        self.assertIsNone(select_gpu_device(devices, model_4b, env={"LONGYU_LLAMA_DEVICE": "cpu"}))
        self.assertIsNone(select_gpu_device(devices, model_4b, env={"LONGYU_LLAMA_NGL": "0"}))
        self.assertEqual(select_gpu_device(devices, model_4b, env={"LONGYU_LLAMA_DEVICE": "vulkan1"})["id"], "Vulkan1")

        tight = [{"id": "Vulkan0", "backend": "vulkan", "name": "NVIDIA GeForce RTX 4060", "totalMiB": 8192,
                  "freeMiB": 2400, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
        partial_4b = select_gpu_device(tight, model_4b, env={})
        self.assertIsNotNone(partial_4b)
        self.assertEqual(partial_4b["offloadMode"], "partial")
        self.assertTrue(4 <= partial_4b["ngl"] < 32)

        model_9b = 5681018528
        gpu_6g = [{"id": "Vulkan0", "backend": "vulkan", "name": "NVIDIA GeForce RTX 4050 Laptop", "totalMiB": 6144,
                   "freeMiB": 5100, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
        partial_9b = select_gpu_device(gpu_6g, model_9b, env={})
        self.assertIsNotNone(partial_9b)
        self.assertEqual(partial_9b["offloadMode"], "partial")
        self.assertTrue(16 <= partial_9b["ngl"] <= 30)

        tiny = [{"id": "Vulkan0", "backend": "vulkan", "name": "NVIDIA GeForce GTX 1050", "totalMiB": 2048,
                 "freeMiB": 900, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
        self.assertIsNone(select_gpu_device(tiny, model_4b, env={}))

        software_only = [d for d in devices if d["isSoftware"]]
        self.assertIsNone(select_gpu_device(software_only, model_4b, env={}))

        igpu_only = [devices[1]]
        self.assertEqual(select_gpu_device(igpu_only, model_4b, env={})["id"], "Vulkan1")

    def test_探测环境按需扫描GPU设备并展示标签(self):
        binary = self.binary("runtime/llama-server.exe")
        self.binary("models/qwen3.5-4b-longyu-q4_k_m.gguf")
        output = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)\n"
        ok = Mock(returncode=0, stdout=output, stderr="")
        devices = probe_local_model_devices(binary, runner=Mock(return_value=ok))
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["id"], "Vulkan0")
        self.assertEqual(probe_local_model_devices(binary, runner=Mock(side_effect=OSError)), [])

        with patch.object(local_model, "probe_local_model_devices", return_value=devices):
            info = detect_local_model_environment(self.directory, probe_devices=True)
        self.assertEqual(info["acceleration"], "gpu")
        self.assertEqual(info["backend"], "vulkan")
        self.assertEqual(info["selectedDevice"]["id"], "Vulkan0")
        self.assertEqual(info["accelerationLabel"], "Vulkan (AMD Radeon RX 9070 XT)")

    def test_CUDA与ROCm优先于Vulkan且检测不到自动退回Vulkan与支持自选设备(self):
        rocm_and_vulkan = parse_llama_devices(
            "Available devices:\n"
            "  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)\n"
            "  Vulkan1: AMD Radeon(TM) Graphics (32148 MiB, 30541 MiB free)\n"
            "  ROCm0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)\n"
        )
        model_9b = 5681018528
        chain = local_model.select_gpu_fallback_chain(rocm_and_vulkan, model_9b, compute_device="auto", env={})
        self.assertEqual([d["id"] for d in chain], ["ROCm0", "Vulkan0", "Vulkan1"])
        self.assertEqual(select_gpu_device(rocm_and_vulkan, model_9b, env={})["backendGroup"], "rocm")

        # 手动指定 Vulkan0（独显 Vulkan）或 Vulkan1（核显）或纯 CPU
        picked_vk0 = select_gpu_device(rocm_and_vulkan, model_9b, compute_device="vulkan::Vulkan0", env={})
        self.assertEqual((picked_vk0["id"], picked_vk0["backendGroup"]), ("Vulkan0", "vulkan"))
        picked_vk1 = select_gpu_device(rocm_and_vulkan, model_9b, compute_device="vulkan::Vulkan1", env={})
        self.assertEqual((picked_vk1["id"], picked_vk1["backendGroup"]), ("Vulkan1", "vulkan"))
        self.assertIsNone(select_gpu_device(rocm_and_vulkan, model_9b, compute_device="cpu", env={}))

        # 检测不到 ROCm/CUDA 时自动退回 Vulkan
        vulkan_only = [d for d in rocm_and_vulkan if d["backendGroup"] == "vulkan"]
        fallback = select_gpu_device(vulkan_only, model_9b, compute_device="auto", env={})
        self.assertEqual((fallback["id"], fallback["backendGroup"]), ("Vulkan0", "vulkan"))

        # NVIDIA CUDA 优先于 Vulkan
        cuda_and_vulkan = parse_llama_devices(
            "Available devices:\n"
            "  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)\n"
            "  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)\n"
        )
        cuda_chain = local_model.select_gpu_fallback_chain(cuda_and_vulkan, model_9b, compute_device="auto", env={})
        self.assertEqual([d["id"] for d in cuda_chain], ["CUDA0", "Vulkan0"])


class LocalModelMessageTests(unittest.TestCase):
    def test_使用解析后的选项与词典并补入逐字条件(self):
        first = "如果还没通电，先别启动。"
        second = "除非已完成校准，否则保持停机。"
        source = f"  {first}\r\n先核对清单。\r\n{second}\r\n"
        rules = [{"pattern": "对齐", "replacement": "核对"}]
        draft = analyze_and_translate(source, "tldr", "ruthless")
        draft["keyPoints"] = [first, "先核对清单。", "若没通电，就别启动。", second]
        expected = translation_messages(source, draft, rules, compact=True)
        messages = build_local_model_messages(source, draft, rules)
        self.assertEqual(messages, [expected[0], {
            "role": "user",
            "content": f"待核对的原文要点（条件连同结果保留）\n{first}\n{second}\n\n"
                       '词典（原词、译词）[["对齐","核对"]]\n龙语原文\n' + source,
        }])
        self.assertEqual(draft["keyPoints"], [first, "先核对清单。", "若没通电，就别启动。", second])

    def test_条件字数上限和注水方向(self):
        for direction, length, include in (("to_plain", 400, True), ("to_plain", 401, False),
                                           ("to_dragon", 40, False)):
            with self.subTest(direction=direction, length=length):
                condition = "若" + "甲" * (length - 2) + "。"
                draft = analyze_and_translate(condition, direction=direction)
                draft["keyPoints"] = [condition]
                expected = translation_messages(condition, draft, None, compact=True)
                if include:
                    expected[1]["content"] = (
                        f"待核对的原文要点（条件连同结果保留）\n{condition}\n\n" + expected[1]["content"]
                    )
                self.assertEqual(build_local_model_messages(condition, draft), expected)

    def test_长段学术龙语龙转人走直白人话且过滤假条件句(self):
        source = (
            "若仅就本次进食体验而论，我认为这碗面太咸了，根本没法吃。"
            "值得指出的是，单凭个人主观感受尚不足以证明制作过程存在普遍问题，一方面其他人可能可以接受，另一方面也不宜据此作出过度外推。"
            "如果烧到39度半或者抽搐立刻去急诊。"
            + "此外，目前并没有充足的证据表明该情况具有持续性，上述判断仅作为主观参考。" * 5
        )
        draft = analyze_and_translate(source, style="auto", direction="auto")
        msgs = build_local_model_messages(source, draft)
        self.assertIn("直白人话", msgs[0]["content"])
        self.assertNotIn("极简要点", msgs[0]["content"])
        self.assertNotIn("锐评嘴替", msgs[0]["content"])
        self.assertIn("如果烧到39度半或者抽搐立刻去急诊", msgs[1]["content"])
        self.assertNotIn("待核对的原文要点（条件连同结果保留）\n若仅就本次进食体验而论", msgs[1]["content"])


class LocalModelTests(DirectoryCase):
    def setUp(self):
        super().setUp()
        self.binary_path = self.binary("runtime/llama-server.exe")
        self.first = self.binary("models/Longyu-2B.gguf")
        self.second = self.binary("models/Qwen3.5-2B.gguf")
        self.children = []
        self.spawn = Mock(side_effect=self.launch)
        self.http = Mock(side_effect=self.exchange)
        self.host = LocalLlamaRuntime(self.directory, popen_fn=self.spawn, opener_fn=self.http)
        self.addCleanup(self.host.stop)
        self.enterContext(patch.object(local_model, "get_local_model_runtime", return_value=self.host))

    def launch(self, args, **options):
        child = Mock(pid=None, returncode=None)
        child.poll.side_effect = lambda: child.returncode
        child.kill.side_effect = lambda: setattr(child, "returncode", -1)
        self.children.append(child)
        return child

    def exchange(self, req, timeout):
        if req.get_method() == "GET":
            self.assertTrue(req.full_url.endswith("/health"))
            reply = io.BytesIO(b'{"status":"ok"}')
            reply.status = 200
            return reply
        self.assertTrue(req.full_url.endswith("/v1/chat/completions"))
        return Reply("<think>测试思考块</think>感谢你的提问。周五交稿。")

    def translate(self, **options):
        return translate_request("周五交稿。", style="auto", direction="auto", mode="local_model",
                                 **({"fallback_to_local": False} | options))

    def test_首次使用才启动纯CPU进程且复用模型(self):
        self.assertIs(get_local_model_runtime(), get_local_model_runtime())
        self.assertIsNot(get_local_model_runtime(), self.host)
        detect_local_model_environment(self.directory)
        translate_request(SOURCE)
        self.assertEqual(translate_request("  ", mode="local_model")["translatedText"], "")
        self.spawn.assert_not_called()
        for _ in range(2):
            draft = self.translate()
            self.assertEqual((draft["engine"], draft["meta"]["provider"], draft["meta"]["model"]),
                             ("local_model", "local_model", "Longyu-2B.gguf"))
            self.assertGreaterEqual(draft["meta"]["durationMs"], 0)
            self.assertEqual((draft["requestedDirection"], draft["direction"], draft["style"]), ("auto", "to_dragon", "tldr"))
            self.assertNotIn("测试思考块", json.dumps(draft, ensure_ascii=False))
            self.assertEqual(draft["translatedText"], "感谢你的提问。周五交稿。")
            self.assertFalse(draft["warnings"])
            self.assertEqual(draft["highlights"][0]["text"], "感谢你的提问")
        self.spawn.assert_called_once()
        (args,), kw = self.spawn.call_args
        port = args[args.index("--port") + 1]
        self.assertTrue(0 < int(port) < 65536)
        self.assertEqual(args[:10], [self.binary_path, "-m", self.first, "--host", "127.0.0.1", "--port", port,
                                     "-ngl", "0", "-c"])
        self.assertEqual(args[10:12], ["4096", "-t"])
        self.assertGreaterEqual(int(args[12]), 1)
        self.assertEqual(args[13:], ["-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--reasoning-budget", "0"])
        self.assertEqual((kw["creationflags"], kw["shell"]), (NO_WINDOW, False))
        requests = [c.args[0] for c in self.http.call_args_list]
        self.assertEqual([r.full_url for r in requests], [f"http://127.0.0.1:{port}" + path for path in
                         ("/health", "/v1/chat/completions", "/v1/chat/completions")])
        data = json.loads(requests[-1].data)
        self.assertEqual((data["max_tokens"], data["temperature"], data["cache_prompt"], data["chat_template_kwargs"]),
                         (768, .25, True, {"enable_thinking": False}))
        self.assertEqual(data["model"], "Longyu-2B.gguf")
        self.assertIn("纯文本", data["messages"][0]["content"])
        self.assertIn("职场高情商", data["messages"][0]["content"])
        self.assertNotIn("highlights", data["messages"][0]["content"])
        self.assertIn("周五交稿。", data["messages"][1]["content"])

    def test_本地小模型脱水时提示原句条件及结果(self):
        condition = "如果没收到门禁码，周四09:20别去取件。"
        source = "这是一个很重要的问题。值得注意的是，" + condition + "希望以上说明对你有所帮助。"
        translate_request(source, style="plain", direction="to_plain", mode="local_model", fallback_to_local=False)
        data = json.loads(self.http.call_args.args[0].data)
        self.assertEqual(data["messages"], build_local_model_messages(source, analyze_and_translate(source)))
        prompt = data["messages"][1]["content"]
        self.assertTrue(prompt.startswith(f"待核对的原文要点（条件连同结果保留）\n{condition}\n\n"))
        self.assertTrue(prompt.endswith("龙语原文\n" + source))

    def test_健康检查等待加载完成且关闭响应(self):
        pending = io.BytesIO(b'{"status":"loading model"}')
        pending.status = 503
        self.http.side_effect = [pending, self.exchange(Mock(full_url="/health", get_method=lambda: "GET"), 1),
                                 Reply("周五交稿。")]
        self.translate()
        self.assertTrue(pending.closed)
        self.assertEqual([c.args[0].get_method() for c in self.http.call_args_list], ["GET", "GET", "POST"])

    def test_模型切换及外部模型和无黑窗清理(self):
        self.translate()
        self.children[0].pid = 12345
        with patch.object(local_model, "_WINDOWS", True), patch.object(subprocess, "run") as cleanup:
            options = {"model_path": Path(self.second).name}
            self.assertEqual(self.translate(local_model_options=options)["meta"]["model"], Path(self.second).name)
            args, kw = cleanup.call_args
            self.assertEqual(args[0][1:], ["/PID", "12345", "/T", "/F"])
            self.assertEqual((kw["shell"], kw["creationflags"]), (False, NO_WINDOW))
        self.children[0].wait.assert_called_once()
        self.assertEqual(self.spawn.call_args.args[0][2], self.second)
        other = self.binary("外部/单独模型.GGUF")
        self.translate(local_model_options={"model_path": other, "models_dir": "空目录"})
        self.assertEqual(self.spawn.call_args.args[0][2], other)
        self.host.stop()
        self.host.stop()
        self.children[-1].kill.assert_called_once()
        self.children[-1].wait.assert_called_once()
        self.translate()
        self.assertEqual(self.spawn.call_count, 4)

    def test_旧运行时去掉预算只重试一次(self):
        def old(args, **options):
            child = self.launch(args, **options)
            if "--reasoning-budget" in args:
                child.returncode = 1
            return child
        self.spawn.side_effect = old
        self.translate()
        self.assertEqual(self.spawn.call_count, 2)
        self.assertNotIn("--reasoning-budget", self.spawn.call_args.args[0])
        self.assertFalse(json.loads(self.http.call_args.args[0].data)["chat_template_kwargs"]["enable_thinking"])
        self.host.stop()
        self.spawn.reset_mock()
        def broken(args, **options):
            child = self.launch(args, **options)
            child.returncode = 9
            return child
        self.spawn.side_effect = broken
        failed = self.translate(fallback_to_local=True)
        self.assertEqual(self.spawn.call_count, 2)
        self.assertEqual((failed["direction"], failed["meta"]["requestedProvider"]), ("to_dragon", "local_model"))
        self.assertIn("退出码", failed["warnings"][-1])

    def test_进程退出清理随运行时注册一次(self):
        with patch.object(local_model.atexit, "register") as register, patch.object(local_model.atexit, "unregister") as unregister:
            self.translate()
            self.translate()
            register.assert_called_once_with(self.host.stop)
            register.call_args.args[0]()
            self.children[0].kill.assert_called_once()
            unregister.assert_called_once_with(self.host.stop)

    def test_长度截断拒收半份译文(self):
        data = {"choices": [{"finish_reason": "length", "message": {"content": "周五如果"}}]}
        reply = io.BytesIO(json.dumps(data).encode())
        reply.status = 200
        self.http.side_effect = lambda req, timeout: self.exchange(req, timeout) if req.get_method() == "GET" else reply
        failed = self.translate(fallback_to_local=True)
        self.assertIn("长度上限", failed["meta"]["fallbackReason"])
        self.assertEqual(failed["translatedText"], analyze_and_translate("周五交稿。", "auto", direction="auto")["translatedText"])

    def test_启动及推理异常均可降级(self):
        for path in (self.binary("models/MMProj-2B.gguf"), str(self.directory / "缺失.gguf"), self.binary_path):
            opts = {"local_model_options": {"model_path": path}}
            self.check_error("config", self.translate, **opts)
            self.assertTrue(self.translate(fallback_to_local=True, **opts)["fallbackUsed"])
        self.spawn.assert_not_called()
        self.spawn.side_effect = OSError
        self.check_error("upstream", self.translate)
        self.spawn.side_effect = self.launch
        for reply in (Reply("回复", 500), Reply("<think>只有思考块"), Reply('{"translatedText":"没写完'), Reply([])):
            self.http.side_effect = lambda req, timeout: self.exchange(req, timeout) if req.get_method() == "GET" else reply
            draft = self.translate(fallback_to_local=True)
            self.assertEqual((draft["fallbackUsed"], draft["engine"], draft["direction"]), (True, "local", "to_dragon"))
            self.assertIn("降级", draft["warnings"][-1])

    def test_取消和总时限覆盖健康检查及推理(self):
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        for stage in ("GET", "POST"):
            for cancel in (True, False):
                with self.subTest(stage=stage, cancel=cancel):
                    self.host.stop()
                    entered, release, event = threading.Event(), threading.Event(), threading.Event()
                    def wait(req, timeout, entered=entered, release=release):
                        if req.get_method() == stage:
                            entered.set()
                            release.wait(4)
                        return self.exchange(req, timeout)
                    self.http.side_effect = wait
                    seconds = 3 if cancel else .25
                    job = pool.submit(self.translate, cancel_event=event, fallback_to_local=True,
                                      local_model_options={"timeout_sec": seconds})
                    try:
                        self.assertTrue(entered.wait(2))
                        if cancel:
                            event.set()
                            self.check_error("cancelled", job.result, timeout=1)
                        else:
                            draft = job.result(timeout=1)
                            self.assertIn("超时", draft["meta"]["fallbackReason"])
                        if stage == "GET":
                            self.children[-1].kill.assert_called_once()
                    finally:
                        release.set()
        stopped = threading.Event()
        stopped.set()
        self.spawn.reset_mock()
        self.check_error("cancelled", self.translate, cancel_event=stopped)
        self.spawn.assert_not_called()

    def test_并发换模等当前请求完成且排队可取消(self):
        entered, release = threading.Event(), threading.Event()
        def hold(req, timeout):
            if req.get_method() == "POST" and not entered.is_set():
                entered.set()
                release.wait(4)
            return self.exchange(req, timeout)
        self.http.side_effect = hold
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(self.translate)
            try:
                self.assertTrue(entered.wait(1))
                opts = {"local_model_options": {"model_path": self.second}}
                cancel = threading.Event()
                queued = pool.submit(self.translate, cancel_event=cancel, **opts)
                cancel.set()
                self.check_error("cancelled", queued.result, timeout=1)
                second = pool.submit(self.translate, **opts)
                self.assertFalse(second.done())
                self.children[0].kill.assert_not_called()
            finally:
                release.set()
            self.assertEqual(first.result(timeout=2)["meta"]["model"], Path(self.first).name)
            self.assertEqual(second.result(timeout=2)["meta"]["model"], Path(self.second).name)
        self.assertEqual(self.spawn.call_count, 2)

    def test_停止会主动唤醒阻塞请求并允许重新启动(self):
        entered, release = threading.Event(), threading.Event()
        def stalled(req, timeout):
            entered.set()
            release.wait(4)
            return self.exchange(req, timeout)
        self.http.side_effect = stalled
        with ThreadPoolExecutor(max_workers=2) as pool:
            job = pool.submit(self.translate, fallback_to_local=True)
            try:
                self.assertTrue(entered.wait(1))
                pool.submit(self.host.stop).result(timeout=1)
                self.check_error("cancelled", job.result, timeout=1)
                self.children[-1].kill.assert_called_once()
            finally:
                release.set()
        self.http.side_effect = self.exchange
        self.assertEqual(self.translate()["meta"]["provider"], "local_model")

    def test_临时本机服务经真实端口完成翻译并退出(self):
        script = """import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        assert self.path == '/health'
        self.reply({'status': 'ok'})
    def do_POST(self):
        assert self.path == '/v1/chat/completions'
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert data['chat_template_kwargs']['enable_thinking'] is False
        self.reply({'choices': [{'message': {'content': '<think>测试</think>校对两份文件。'}}]})
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""
        launched = []
        def start(args, **options):
            child = subprocess.Popen([sys.executable, "-B", "-c", script, args[args.index("--port") + 1]], **options)
            launched.append(child)
            return child
        host = LocalLlamaRuntime(self.directory, popen_fn=start)
        proxy = "http://127.0.0.1:1"
        try:
            with patch.dict(os.environ, {"HTTP_PROXY": proxy, "http_proxy": proxy, "NO_PROXY": "", "no_proxy": ""}):
                result = translate_with_local_model("感谢你的提问。校对两份文件。", runtime=host, timeout_sec=10)
            self.assertEqual(result["translatedText"], "校对两份文件。")
            self.assertIsNone(launched[0].poll())
        finally:
            host.stop()
        self.assertIsNotNone(launched[0].poll())

    def test_自动启用GPU加速且启动失败无感回退CPU(self):
        gpu = [{"id": "Vulkan0", "backend": "vulkan", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
        host = LocalLlamaRuntime(self.directory, popen_fn=self.spawn, opener_fn=self.http,
                                 probe_fn=Mock(return_value=gpu))
        self.addCleanup(host.stop)
        with patch.object(local_model, "get_local_model_runtime", return_value=host), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LONGYU_LLAMA_DEVICE", None)
            os.environ.pop("LONGYU_LLAMA_NGL", None)
            draft = self.translate()
        self.assertEqual((draft["meta"]["acceleration"], draft["meta"]["device"], draft["meta"]["deviceName"]),
                         ("gpu", "Vulkan0", "AMD Radeon RX 9070 XT"))
        args = self.spawn.call_args.args[0]
        self.assertEqual(args[args.index("--device"):args.index("--device") + 4], ["--device", "Vulkan0", "-ngl", "99"])

        host.stop()
        self.spawn.reset_mock()
        def gpu_fail(cmd, **options):
            child = self.launch(cmd, **options)
            if "--device" in cmd:
                child.returncode = 3
            return child
        self.spawn.side_effect = gpu_fail
        with patch.object(local_model, "get_local_model_runtime", return_value=host):
            fallback = self.translate()
        self.assertEqual(self.spawn.call_count, 3)
        self.assertEqual(fallback["meta"]["acceleration"], "cpu")
        self.assertNotIn("device", fallback["meta"])
        last_args = self.spawn.call_args.args[0]
        self.assertNotIn("--device", last_args)
        self.assertEqual(last_args[last_args.index("-ngl") + 1], "0")

    def test_SSE流式吐字与速度和重译采样参数透传(self):
        chunks = [
            'data: {"choices":[{"delta":{"content":"<think>内"}}]}\n\n'.encode("utf-8"),
            'data: {"choices":[{"delta":{"content":"部</think>就一般情况而言，"}}]}\n\n'.encode("utf-8"),
            'data: {"choices":[{"delta":{"content":"周五交稿。"},"finish_reason":"stop"}],"timings":{"predicted_per_second":64.5,"predicted_n":12}}\n\n'.encode("utf-8"),
            b'data: [DONE]\n\n',
        ]
        sse_reply = io.BytesIO(b"".join(chunks))
        sse_reply.status = 200
        sse_reply.headers = {"Content-Type": "text/event-stream"}
        self.http.side_effect = lambda req, timeout: self.exchange(req, timeout) if req.get_method() == "GET" else sse_reply
        partials = []
        draft = self.translate(local_model_options={
            "on_stream": partials.append,
            "temperature": 0.68,
            "presence_penalty": 0.25,
            "seed": 12345,
        })
        self.assertEqual(draft["translatedText"], "就一般情况而言，周五交稿。")
        self.assertEqual(draft["meta"]["genTps"], 64.5)
        self.assertTrue(partials)
        self.assertNotIn("<think>", "".join(partials))
        sent = json.loads(self.http.call_args.args[0].data)
        self.assertEqual((sent["stream"], sent["temperature"], sent["presence_penalty"], sent["seed"]),
                         (True, 0.68, 0.25, 12345))

    def test_GPU推理中途崩溃自动降级CPU重试(self):
        gpu = [{"id": "Vulkan0", "backend": "vulkan", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
        host = LocalLlamaRuntime(self.directory, popen_fn=self.spawn, opener_fn=self.http,
                                 probe_fn=Mock(return_value=gpu))
        self.addCleanup(host.stop)
        posts = {"count": 0}
        def crash_on_gpu_post(req, timeout):
            if req.get_method() == "POST":
                posts["count"] += 1
                if posts["count"] == 1:
                    self.children[-1].returncode = -11
                    raise URLError("gpu crashed")
            return self.exchange(req, timeout)
        self.http.side_effect = crash_on_gpu_post
        with patch.object(local_model, "get_local_model_runtime", return_value=host):
            draft = self.translate()
        self.assertEqual(self.spawn.call_count, 2)
        self.assertEqual(draft["meta"]["acceleration"], "cpu")
        self.assertEqual(draft["translatedText"], "感谢你的提问。周五交稿。")

    def test_ROCm运行时启动或推理异常自动退回Vulkan再退回CPU(self):
        rocm_bin = self.binary("runtime/rocm/llama-server.exe")
        vulkan_bin = self.binary_path

        def multi_probe(bin_path):
            if str(bin_path) == str(rocm_bin):
                return [{"id": "ROCm0", "backend": "rocm", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                         "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
            return [{"id": "Vulkan0", "backend": "vulkan", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                     "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]

        host = LocalLlamaRuntime(self.directory, popen_fn=self.spawn, opener_fn=self.http, probe_fn=multi_probe)
        self.addCleanup(host.stop)

        # 场景1：ROCm 正常时自动首选 ROCm 运行时
        with patch.object(local_model, "get_local_model_runtime", return_value=host), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LONGYU_LLAMA_DEVICE", None)
            os.environ.pop("LONGYU_LLAMA_NGL", None)
            ok = self.translate()
        self.assertEqual((ok["meta"]["backend"], ok["meta"]["device"]), ("rocm", "ROCm0"))
        self.assertEqual(self.spawn.call_args.args[0][0], rocm_bin)

        # 场景2：ROCm 运行时启动失败时，自动切换 Vulkan 运行时与 Vulkan0，而不是直接掉纯 CPU
        host.stop()
        self.spawn.reset_mock()

        def rocm_fail(cmd, **options):
            child = self.launch(cmd, **options)
            if cmd[0] == rocm_bin:
                child.returncode = 2
            return child

        self.spawn.side_effect = rocm_fail
        with patch.object(local_model, "get_local_model_runtime", return_value=host):
            degraded = self.translate()
        self.assertEqual((degraded["meta"]["acceleration"], degraded["meta"]["backend"], degraded["meta"]["device"]),
                         ("gpu", "vulkan", "Vulkan0"))
        self.assertEqual(self.spawn.call_args.args[0][0], vulkan_bin)

        # 场景3：手动指定纯 CPU 时直接走 -ngl 0
        host.stop()
        self.spawn.reset_mock()
        self.spawn.side_effect = self.launch
        with patch.object(local_model, "get_local_model_runtime", return_value=host):
            cpu_only = self.translate(local_model_options={"compute_device": "cpu"})
        self.assertEqual((cpu_only["meta"]["acceleration"], cpu_only["meta"]["backend"]), ("cpu", "cpu"))
        self.assertEqual(self.spawn.call_args.args[0][self.spawn.call_args.args[0].index("-ngl") + 1], "0")

    def test_热进程同模型同设备复用时跳过重复设备探测(self):
        rocm_bin = self.binary("runtime/rocm/llama-server.exe")
        probe_calls = []

        def counting_probe(bin_path):
            probe_calls.append(str(bin_path))
            if str(bin_path) == str(rocm_bin):
                return [{"id": "ROCm0", "backend": "rocm", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                         "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]
            return [{"id": "Vulkan0", "backend": "vulkan", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304,
                     "freeMiB": 15419, "isSoftware": False, "isDiscrete": True, "isIntegrated": False}]

        host = LocalLlamaRuntime(self.directory, popen_fn=self.spawn, opener_fn=self.http, probe_fn=counting_probe)
        self.addCleanup(host.stop)
        with patch.object(local_model, "get_local_model_runtime", return_value=host), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LONGYU_LLAMA_DEVICE", None)
            os.environ.pop("LONGYU_LLAMA_NGL", None)
            first = self.translate(local_model_options={"compute_device": "rocm::ROCm0"})
            calls_after_first = len(probe_calls)
            second = self.translate(local_model_options={"compute_device": "rocm::ROCm0"})
            self.assertEqual(len(probe_calls), calls_after_first)
            self.assertEqual((first["meta"]["device"], second["meta"]["device"]), ("ROCm0", "ROCm0"))
            self.assertEqual(self.spawn.call_count, 1)

            # 切换计算设备后必须重新探测并重启目标后端
            switched = self.translate(local_model_options={"compute_device": "vulkan::Vulkan0"})
            self.assertGreater(len(probe_calls), calls_after_first)
            self.assertEqual((switched["meta"]["backend"], switched["meta"]["device"]), ("vulkan", "Vulkan0"))
            self.assertEqual(self.spawn.call_count, 2)


class DispatchTests(ProviderCase):
    def test_双向决策传给三个引擎且保留请求选项(self):
        for mode in ("local_model", "llm", "codex"):
            for request, original, direction in (("auto", "周五17点交稿。", "to_dragon"), ("auto", SOURCE, "to_plain"),
                                                 ("to_dragon", "周五17点交稿。", "to_dragon")):
                with self.subTest(mode=mode, request=request, original=original):
                    runner = Mock(side_effect=lambda text, **kw: kw["fallback_result"])
                    result = translate_request(original, mode=mode, style="auto", direction=request,
                                               **{mode + "_runner": runner}, fallback_to_local=False)
                    args = runner.call_args.kwargs
                    self.assertEqual((args["direction"], args["style"]), (direction, result["style"]))
                    self.assertEqual((result["requestedDirection"], result["requestedStyle"]), (request, "auto"))

    def test_非法方向和风格在降级前拒绝(self):
        for options in ({"direction": "双向"}, {"direction": []}, {"style": "自动选择"}):
            for call, args in ((translate_request, {"mode": "local_model"}),
                               (translate_with_codex, {}), (translate_with_local_model, {}),
                               (translate_with_llm, {"base_url": LOCAL_URL, "model": "测试"})):
                self.check_error("config", call, SOURCE, **options, **args)

    def test_本地模式与空白输入(self):
        runner = Mock()
        for mode in ("local", "codex", "llm"):
            result = translate_request(" \r\n　", mode=mode, fallback_to_local=False, codex_runner=runner, llm_runner=runner)
            self.assertEqual((result["meta"]["provider"], result["translatedText"]), ("local", ""))
            self.assertTrue(result["warnings"])
        runner.assert_not_called()
        result = translate_request(SOURCE, style="tldr", aggressiveness="ruthless",
                                   custom_rules=[{"pattern": "交稿", "replacement": "交终稿"}])
        self.assertEqual(result["translatedText"], "- 周五交终稿。")
        self.assertEqual(result["highlights"][-1]["label"], "官僚学术水话")

    def test_调度校验和五万码点边界(self):
        for text, opts in ((None, {}), ("甲", {"mode": "错误"}), ("🐉"*50001, {}), ("甲", {"fallback_to_local": 1})):
            self.check_error("config", translate_request, text, **opts)
        self.assertEqual(translate_request("🐉"*50000)["metrics"]["originalChars"], 50000)

    def test_可选引擎透传归一化选项和本地证据(self):
        rules = [{"pattern": "交稿", "replacement": "交终稿"}]
        for mode in ("codex", "llm"):
            runner = Mock(side_effect=lambda text, **kw: dict(kw["fallback_result"], engine=mode))
            opts = dict(model="demo", base_url=LOCAL_URL, api_key=KEY, effort="ultra", timeout_sec=1,
                        bin_path="忽略", popen_fn="忽略", opener_fn="忽略")
            result = translate_request(SOURCE, style="sharp", aggressiveness="ruthless", custom_rules=rules, mode=mode,
                                       codex_runner=runner, llm_runner=runner, llm_options=opts, codex_options=opts)
            kw = runner.call_args.kwargs
            self.assertEqual((kw["style"], kw["aggressiveness"], kw["custom_rules"]), ("sharp", "ruthless", rules))
            self.assertEqual(kw["fallback_result"]["highlights"][-1]["ruleId"], "custom-1")
            self.assertEqual(kw["effort"] if mode == "codex" else kw["api_key"], "ultra" if mode == "codex" else KEY)
            self.assertFalse({"bin_path", "popen_fn", "opener_fn"} & kw.keys())
            self.assertEqual(result["engine"], mode)

    def test_降级保留译稿告警且关闭时抛错(self):
        rules = [{"pattern": ""}, {"pattern": "交稿", "replacement": "交终稿"}]
        local = analyze_and_translate(SOURCE, custom_rules=rules)
        for mode in ("codex", "llm"):
            runner = Mock(side_effect=ProviderError("upstream", "模型服务暂时不可用。"))
            opts = dict(mode=mode, custom_rules=rules, codex_runner=runner, llm_runner=runner)
            result = translate_request(SOURCE, **opts)
            self.assertTrue(result["fallbackUsed"])
            self.assertEqual(result["meta"]["requestedProvider"], mode)
            self.assertEqual(result["meta"]["provider"], "local")
            self.assertEqual(result["highlights"], local["highlights"])
            self.assertEqual(result["translatedText"], local["translatedText"])
            self.assertEqual(result["warnings"][:-1], local["warnings"])
            self.assertIn(result["meta"]["fallbackReason"], result["warnings"][-1])
            self.check_error("upstream", translate_request, SOURCE, **opts, fallback_to_local=False)

    def test_配置错误超时与未知异常的降级(self):
        for options in (dict(mode="codex", codex_options=[]), dict(mode="llm", llm_options={}),
                        dict(mode="codex", codex_options={"effort": "错误"}), dict(mode="llm", llm_options={"model": "m"})):
            self.check_error("config", translate_request, SOURCE, **options, fallback_to_local=False)
            self.assertTrue(translate_request(SOURCE, **options)["fallbackUsed"])
        for exc, code in ((TimeoutError(KEY), "timeout"), (ValueError(KEY), "upstream"),
                          (ProviderError("upstream", "错误回显 " + KEY), "upstream")):
            opts = dict(mode="llm", llm_options={"api_key": KEY}, llm_runner=Mock(side_effect=exc))
            self.check_error(code, translate_request, SOURCE, fallback_to_local=False, **opts)
            self.assertNotIn(KEY, json.dumps(translate_request(SOURCE, **opts), ensure_ascii=False))

    def test_取消优先于降级和成功(self):
        for mode in ("codex", "llm"):
            for fallback in (True, False):
                runner = Mock(side_effect=ProviderError("cancelled", "用户已取消。"))
                self.check_error("cancelled", translate_request, SOURCE, mode=mode, codex_runner=runner,
                                 llm_runner=runner, fallback_to_local=fallback)
            for finish in (True, False):
                cancel = threading.Event()
                def stop(text, **kw):
                    kw["cancel_event"].set()
                    if finish:
                        return kw["fallback_result"]
                    raise TimeoutError
                self.check_error("cancelled", translate_request, SOURCE, mode=mode, cancel_event=cancel,
                                 codex_runner=stop, llm_runner=stop)


class StorageTests(DirectoryCase):
    def test_桌面双自动默认及旧设置补齐(self):
        initial = storage.load_settings(self.directory, desktop=True)
        self.assertEqual([initial[k] for k in ("direction", "style", "mode", "fallback_to_local", "local_model_path", "local_model_timeout_sec")],
                         ["auto", "auto", "local_model", False, "", 120])
        (self.directory / "settings.json").write_text('{"style":"sharp","mode":"codex","fallback_to_local":true}', encoding="utf-8")
        old = storage.load_settings(self.directory, desktop=True)
        self.assertEqual((old["style"], old["mode"], old["fallback_to_local"], old["local_model_timeout_sec"]),
                         ("sharp", "local_model", False, 120))
        settings = storage.save_settings(dict(direction="to_dragon", mode="local_model", local_model_path="新模型.gguf",
                                              local_model_timeout_sec=31), self.directory, desktop=True)
        options = storage.translation_options(settings, [], settings["mode"])
        self.assertEqual((options["direction"], options["mode"], options["fallback_to_local"]), ("to_dragon", "local_model", False))
        self.assertEqual(options["local_model_options"], {"model_path": "新模型.gguf", "timeout_sec": 31, "compute_device": "auto"})
        invalid = storage.save_settings(dict(direction=[], local_model_timeout_sec=-3, local_model_path=9),
                                        self.directory, desktop=True)
        self.assertEqual((invalid["direction"], invalid["local_model_timeout_sec"], invalid["local_model_path"]), ("auto", 120, ""))

    def test_相同原译文按方向独立保存且旧版视作正向(self):
        old = {"originalText": "相同文本", "translatedText": "相同译文"}
        first = storage.append_history(old, self.directory)
        updated = storage.append_history(old | {"direction": "to_plain"}, self.directory)
        self.assertEqual(first["id"], updated["id"])
        reverse = storage.append_history(old | {"direction": "to_dragon"}, self.directory)
        self.assertNotEqual(reverse["id"], updated["id"])
        self.assertEqual([r["direction"] for r in storage.load_history(self.directory)], ["to_dragon", "to_plain"])

    def test_默认目录和初始设置(self):
        with patch.dict(os.environ, {"APPDATA": str(self.directory)}):
            settings = storage.load_settings()
            self.assertEqual((settings["theme"], settings["style"], settings["aggressiveness"], settings["mode"]),
                             ("day", "plain", "standard", "local"))
            self.assertNotIn("watch_clipboard", settings)
            self.assertNotIn("always_on_top", settings)
            self.assertEqual((settings["codex_model"], settings["codex_effort"]), ("gpt-6.2-sol", "medium"))
            self.assertEqual(storage.load_settings(desktop=True)["codex_model"], "gpt-6.2-sol")
            storage.save_settings({"theme": "night", "codex_model": "gpt-6.2-astra"})
            self.assertEqual(storage.load_settings(desktop=True)["codex_model"], "gpt-6.2-astra")
            self.assertTrue((self.directory / "GptLongyuTranslator/settings.json").is_file())
        with patch.dict(os.environ, {"APPDATA": ""}), patch.object(Path, "home", return_value=self.directory):
            storage.save_settings({"mode": "codex"})
            self.assertTrue((self.directory / ".gpt-longyu-translator/settings.json").is_file())

    def test_设置部分更新和词典往返(self):
        settings = dict(theme="night", auto_translate=False,
                        style="sharp", aggressiveness="ruthless", mode="llm", codex_effort="ultra",
                        codex_timeout_sec=13, fallback_to_local=False, base_url=LOCAL_URL, api_key=KEY, model="测试")
        storage.save_settings(settings, self.directory)
        storage.save_settings({"codex_model": "other"}, self.directory)
        read = storage.load_settings(self.directory)
        self.assertEqual(read, storage.DEFAULT_SETTINGS | settings | {"codex_model": "other"})
        rules = [{"pattern": "/甲|乙/i", "replacement": "丙", "category": "flattery", "enabled": False}]
        storage.save_rules(rules, self.directory)
        self.assertEqual(storage.load_rules(self.directory), rules)

    def test_缺失损坏与非法类型的存储(self):
        for name, load, default in (("settings", storage.load_settings, storage.DEFAULT_SETTINGS),
                                    ("rules", storage.load_rules, []), ("history", storage.load_history, [])):
            path = self.directory / (name + ".json")
            self.assertEqual(load(self.directory), default)
            for damaged in (b"\xff", b"{", b"17"):
                path.write_bytes(damaged)
                self.assertEqual(load(self.directory), default)
        (self.directory / "settings.json").write_text('{"theme":"wrong","watch_clipboard":"true"}', encoding="utf-8")
        self.assertEqual(storage.load_settings(self.directory), storage.DEFAULT_SETTINGS)

    def test_原子替换失败和序列化失败保留旧文件(self):
        storage.save_settings({"theme": "night"}, self.directory)
        original = (self.directory / "settings.json").read_bytes()
        def fail(temporary, destination):
            self.assertEqual(Path(temporary).parent, Path(destination).parent)
            self.assertEqual(json.loads(Path(temporary).read_bytes())["theme"], "day")
            raise OSError("测试断电")
        with patch.object(os, "replace", side_effect=fail), self.assertRaisesRegex(OSError, "本地数据"):
            storage.save_settings({"theme": "day"}, self.directory)
        self.assertEqual((self.directory / "settings.json").read_bytes(), original)
        storage.save_rules([{"pattern": "旧词"}], self.directory)
        with self.assertRaisesRegex(ValueError, "JSON"):
            storage.save_rules([{"pattern": "新词", "无效": object()}], self.directory)
        self.assertEqual(storage.load_rules(self.directory), [{"pattern": "旧词"}])
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_相邻去重更新时间和完整译稿(self):
        result = analyze_and_translate("🐉感谢你的提问！周五交稿。")
        entry = dict(time=1, mode="local", result=result)
        first = storage.append_history(entry, self.directory)
        second = storage.append_history(dict(entry, result=dict(result, warnings=["复核完成。"])), self.directory)
        self.assertEqual(first["id"], second["id"])
        self.assertGreater(second["timestamp"], first["timestamp"])
        self.assertEqual(second["time"], second["timestamp"])
        self.assertEqual(storage.load_history(self.directory), [second])
        self.assertEqual(second["result"]["highlights"], result["highlights"])
        self.assertEqual(entry["time"], 1)
        storage.append_history(dict(entry, mode="codex"), self.directory)
        storage.append_history(entry, self.directory)
        self.assertEqual(len(storage.load_history(self.directory)), 3)

    def test_不同风格和译稿保留独立历史(self):
        original = analyze_and_translate(SOURCE)
        storage.append_history(original, self.directory)
        for changed in ({"style": "sharp"}, {"aggressiveness": "gentle"}, {"translatedText": "另一份译稿。"}):
            storage.append_history(original | changed, self.directory)
        self.assertEqual(len(storage.load_history(self.directory)), 4)

    def test_历史限额单条删除及清空(self):
        for i in range(26):
            storage.append_history(analyze_and_translate(f"第 {i} 份译稿。"), self.directory)
        entries = storage.load_history(self.directory)
        self.assertEqual([e["originalText"] for e in entries], [f"第 {i} 份译稿。" for i in range(25, 5, -1)])
        storage.delete_history(entries[7]["id"], self.directory)
        storage.delete_history("不存在", self.directory)
        self.assertEqual(storage.load_history(self.directory), entries[:7] + entries[8:])
        storage.clear_history(self.directory)
        self.assertEqual(storage.load_history(self.directory), [])

    def test_并发追加与部分设置更新(self):
        def append(i):
            storage.append_history({"originalText": str(i), "translatedText": "已译"}, self.directory)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(append, range(20)))
            list(pool.map(lambda item: storage.save_settings(item, self.directory), ({"theme": "night"}, {"mode": "codex"})))
        entries = storage.load_history(self.directory)
        self.assertEqual({e["originalText"] for e in entries}, {str(i) for i in range(20)})
        self.assertEqual(len({e["id"] for e in entries}), 20)
        settings = storage.load_settings(self.directory)
        self.assertEqual((settings["theme"], settings["mode"]), ("night", "codex"))

    def test_两个独立实例同时追加历史(self):
        code = ("import sys\nfrom longyu.storage import append_history\n"
                "for i in range(8):\n"
                " append_history({'originalText':sys.argv[2]+str(i),'translatedText':'已译'},sys.argv[1])\n")
        def launch(prefix):
            subprocess.run([sys.executable, "-B", "-c", code, str(self.directory), prefix],
                           cwd=Path(__file__).resolve().parents[1], check=True, timeout=15,
                           capture_output=True, shell=False, creationflags=NO_WINDOW)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(launch, ("甲", "乙")))
        records = storage.load_history(self.directory)
        self.assertEqual({e["originalText"] for e in records}, {p + str(i) for p in ("甲", "乙") for i in range(8)})
