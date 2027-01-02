"""白龙工作台的原生交互、命令行、图标和异步退出回归测试。"""

import gc
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch
import zlib

from build_icon import BADGE_PATH, ICON_PATH, IRIS, SIZES, build_icon
import main as cli_main
from longyu import APP_VERSION, ProviderError, storage, translate_request
from longyu.gui import SOURCE_HINT, Workbench, enable_high_dpi
from longyu.gui_dialogs import ENGINES, MODEL_HINT
from longyu.gui_theme import PALETTES


ROOT = Path(__file__).resolve().parents[1]
DRAGON = "以下分析仅供参考。周五交稿。"
PLAIN = "如果周五下雨，就把会议改到15点。"
GGUF = {
    "available": True,
    "runtimePath": "测试/runtime/llama-server.exe",
    "defaultModelName": "甲.gguf",
    "models": [{"name": "甲.gguf"}, {"name": "乙.gguf"}],
    "gpuDevices": [{"id": "Vulkan0", "name": "AMD Radeon RX 9070 XT", "totalMiB": 16304, "freeMiB": 15419}],
    "selectedDevice": {"id": "Vulkan0", "name": "AMD Radeon RX 9070 XT"},
    "acceleration": "gpu",
    "accelerationLabel": "GPU (AMD Radeon RX 9070 XT)",
}


def fake_local_model_translate(text, **options):
    result = translate_request(text, direction=options.get("direction", "auto"), style=options.get("style", "auto"),
                               aggressiveness=options.get("aggressiveness", "standard"), mode="local")
    result["engine"] = "local_model"
    result["meta"] = {"provider": "local_model", "model": "甲.gguf", "acceleration": "gpu"}
    return result


def run_python(*args, cwd=ROOT):
    with tempfile.TemporaryDirectory() as directory:
        return subprocess.run([sys.executable, "-B", *args], cwd=cwd, env=dict(os.environ, APPDATA=directory),
                              capture_output=True, encoding="utf-8", timeout=25)


def clipboard_roundtrip():
    if os.name == "nt":
        # 新进程使用独立的 Windows 窗口站。可以实测系统剪贴板，同时保留用户剪贴板的全部格式。
        import ctypes
        from ctypes import wintypes
        user = ctypes.WinDLL("user32", use_last_error=True)
        user.CreateWindowStationW.restype = user.CreateDesktopW.restype = wintypes.HANDLE
        station = user.CreateWindowStationW(None, 0, 0x37F, None)
        if not station or not user.SetProcessWindowStation(wintypes.HANDLE(station)):
            raise ctypes.WinError(ctypes.get_last_error())
        desktop = user.CreateDesktopW("LongyuClipboard", None, None, 0, 0x1FF, None)
        if not desktop or not user.SetThreadDesktop(wintypes.HANDLE(desktop)):
            raise ctypes.WinError(ctypes.get_last_error())
    enable_high_dpi()
    with tempfile.TemporaryDirectory() as directory, \
            patch("longyu.gui.detect_local_model_environment", return_value=GGUF), \
            patch("longyu.gui.get_local_model_runtime"), \
            patch("longyu.gui.translate_request", side_effect=fake_local_model_translate):
        root = tk.Tk()
        app = Workbench(root, directory)
        try:
            root.update()
            root.clipboard_clear()
            root.clipboard_append(DRAGON)
            app.paste_button.invoke()
            app.go.invoke()
            deadline = time.monotonic() + 5
            while not app.result and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            app.copy_button.invoke()
            copied, toast = root.clipboard_get(), app.notice.get()
            root.clipboard_clear()
            app.editor.focus_force()
            app.editor.event_generate("<Control-Shift-C>")
            root.update()
            print(json.dumps([app.source, copied, toast, root.clipboard_get()]))
        finally:
            app.close()
            for worker in app.workers:
                worker.join()
            if root.tk.call("info", "commands", "."):
                root.update()


class EntryTests(unittest.TestCase):
    def test_四尺寸花结图标与顶栏徽章可重建(self):
        with tempfile.TemporaryDirectory() as directory:
            data = build_icon(Path(directory, "花结.ico")).read_bytes()
            self.assertEqual(Path(directory, BADGE_PATH.name).read_bytes(), BADGE_PATH.read_bytes())
        self.assertEqual(data, ICON_PATH.read_bytes())
        self.assertEqual(struct.unpack_from(">II", BADGE_PATH.read_bytes(), 16), (96, 96))
        self.assertEqual(struct.unpack_from("<3H", data), (0, 1, 4))
        end = 70
        for i, size in enumerate(SIZES):
            w, h, colors, reserved, planes, bits, length, offset = struct.unpack_from("<4B2H2I", data, 6 + 16*i)
            self.assertEqual((w or 256, h or 256, colors, reserved, planes, bits), (size, size, 0, 0, 1, 32))
            self.assertEqual(offset, end)
            self.assertEqual(data[offset:offset+8], b"\x89PNG\r\n\x1a\n")
            end, p = offset + length, offset + 8
            chunks = {}
            while p < end:
                n, kind = struct.unpack_from(">I4s", data, p)
                block = data[p+8:p+8+n]
                self.assertEqual(zlib.crc32(kind + block), struct.unpack_from(">I", data, p+8+n)[0])
                chunks[kind] = block
                p += n + 12
            self.assertEqual((p, tuple(chunks)), (end, (b"IHDR", b"IDAT", b"IEND")))
            self.assertEqual(struct.unpack(">2I5B", chunks[b"IHDR"]), (size, size, 8, 6, 0, 0, 0))
            raw = zlib.decompress(chunks[b"IDAT"])
            stride = 4*size+1
            self.assertEqual(len(raw), size*stride)
            self.assertEqual(raw[4], 0)
            self.assertTrue(any(abs(r-IRIS[0]) < 8 and abs(g-IRIS[1]) < 8 and abs(b-IRIS[2]) < 8 and a == 255
                                for y in range(size) for r, g, b, a in struct.iter_unpack("4B", raw[y*stride+1:(y+1)*stride])))
        self.assertEqual(end, len(data))

    def cli(self, *args):
        proc = run_python(str(ROOT / "main.py"), *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_自检含双向规则自动选型和本地小模型GPU探测(self):
        report = json.loads(self.cli("--self-check"))
        self.assertEqual(report["version"], APP_VERSION)
        for key in ("localTestPassed", "bidirectionalTestPassed", "autoTestPassed"):
            self.assertIs(report[key], True)
        self.assertNotIn("codex", report)
        local_model = report["localModel"]
        self.assertIsInstance(local_model["available"], bool)
        self.assertIsInstance(local_model["models"], list)
        self.assertIn("runtimePath", local_model)
        self.assertIn("gpuDevices", local_model)
        self.assertIn(local_model["acceleration"], ("gpu", "cpu"))
        self.assertNotIn("samplesChecked", report)

    def test_命令行仅保留本地小模型且支持固定与自动双向输出(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"APPDATA": directory}), \
                patch.object(cli_main, "translate_request", side_effect=fake_local_model_translate) as runner:
            out = io.StringIO()
            with patch.object(sys, "stdout", out):
                self.assertEqual(cli_main.main(["--translate", DRAGON, "--direction", "to_plain"]), 0)
            self.assertEqual(out.getvalue().strip(), "周五交稿。")
            self.assertEqual((runner.call_args.kwargs["mode"], runner.call_args.kwargs["fallback_to_local"]),
                             ("local_model", False))

            out = io.StringIO()
            with patch.object(sys, "stdout", out):
                self.assertEqual(cli_main.main(["--translate", PLAIN, "--direction", "to_dragon", "--json"]), 0)
            result = json.loads(out.getvalue())
            self.assertEqual((result["direction"], result["meta"]["provider"]), ("to_dragon", "local_model"))
            self.assertGreater(result["metrics"]["expansionRatio"], 0)
            self.assertIn(PLAIN, result["translatedText"])

            for text, direction in ((DRAGON, "to_plain"), ("🐉" + PLAIN, "to_dragon")):
                out = io.StringIO()
                with patch.object(sys, "stdout", out):
                    self.assertEqual(cli_main.main(["--translate", text, "--json"]), 0)
                parsed = json.loads(out.getvalue())
                self.assertEqual((parsed["requestedDirection"], parsed["direction"], parsed["originalText"]),
                                 ("auto", direction, text))
                self.assertEqual((parsed["requestedStyle"], parsed["meta"]["provider"]), ("auto", "local_model"))

        for removed in ("local", "codex", "llm"):
            with self.assertRaises(SystemExit) as caught, patch.object(sys, "stderr", io.StringIO()):
                cli_main.main(["--translate", PLAIN, "--mode", removed])
            self.assertEqual(caught.exception.code, 2)

    def test_粘贴与按钮和快捷键复制到真实剪贴板(self):
        proc = run_python("-c", "import runpy; runpy.run_path('tests/test_gui.py')['clipboard_roundtrip']()")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), [DRAGON, "周五交稿。", "已复制", "周五交稿。"])


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enable_high_dpi()

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.gguf = self.enterContext(patch("longyu.gui.detect_local_model_environment", return_value=GGUF))
        self.runtime = self.enterContext(patch("longyu.gui.get_local_model_runtime")).return_value
        self.errors = []
        self.open_window()
        self.addCleanup(self.dispose)

    def open_window(self):
        self.root = tk.Tk()
        self.root.attributes("-alpha", 0)
        self.root.report_callback_exception = lambda kind, exc, tb: self.errors.append(exc)
        self.app = Workbench(self.root, self.directory)
        self.root.update()

    def dispose(self):
        if self.root.tk.call("info", "commands", "."):
            self.app.close()
            self.until(lambda: not self.root.tk.call("info", "commands", "."))
        for worker in self.app.workers:
            worker.join(4)
            self.assertFalse(worker.is_alive())
        self.assertEqual(self.errors, [])
        gc.collect()

    def until(self, condition, timeout=5):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, "等待桌面事件超时")
            self.root.update()
            time.sleep(.01)
        self.assertEqual(self.errors, [])

    def test_空白首屏自动探测小模型并显示GPU状态(self):
        app = self.app
        self.until(lambda: "local_model" in app.environments)
        self.assertEqual((app.editor.get("1.0", "end-1c"), app.output.get("1.0", "end-1c")), ("", ""))
        self.assertEqual((app.direction.get(), app.theme.name, app.count.get()), ("auto", "day", "0 字"))
        self.assertIs(self.root.focus_get(), app.editor)
        self.assertEqual(app.source_hint.cget("text"), SOURCE_HINT)
        self.assertTrue(app.source_hint.winfo_ismapped() and app.output_hint.winfo_ismapped())
        self.assertEqual(app.output.cget("state"), "disabled")
        self.assertFalse(app.status.winfo_ismapped() or app.stop_button.winfo_ismapped())
        self.assertTrue(all(b.instate(["disabled"]) for b in (app.copy_button, app.swap_button, app.clear_button)))
        self.assertLessEqual(abs(app.panes.winfo_width()/2-app.panes.sashpos(0)), app.theme.px(8))
        self.assertEqual(len(app.panes.panes()), 2)
        app.panes.sashpos(0, app.panes.winfo_width()//3)
        self.root.update()
        self.assertLess(app.panes.sashpos(0), app.panes.winfo_width()*.4)
        self.assertTrue(app.pill.ready)
        self.assertEqual(app.pill.caption, "内置小模型 · GPU")
        self.gguf.assert_called_once()

    def test_旧设置重开自动迁移为本地小模型且不恢复历史或旧风格(self):
        self.app.close()
        self.until(lambda: not self.root.tk.call("info", "commands", "."))
        old = dict(mode="codex", theme="night", direction="to_plain", style="sharp", aggressiveness="ruthless",
                   fallback_to_local=True, watch_clipboard=True, always_on_top=True)
        (self.directory / "settings.json").write_text(json.dumps(old), encoding="utf-8")
        with patch("longyu.gui.translate_request", side_effect=fake_local_model_translate) as run, \
                patch.object(tk.Tk, "clipboard_get") as read:
            self.open_window()
            app = self.app
            self.until(lambda: "local_model" in app.environments)
            self.assertEqual((app.source, app.result, app.direction.get(), app.theme.name), ("", None, "auto", "night"))
            self.assertFalse(self.root.attributes("-topmost"))
            self.assertEqual((app.settings["mode"], app.settings["fallback_to_local"]), ("local_model", False))
            read.assert_not_called()
            run.assert_not_called()
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(lambda: app.result)
            self.assertEqual((app.result["direction"], app.result["style"], app.result["aggressiveness"]),
                             ("to_dragon", "tldr", "ruthless"))
            self.assertEqual((run.call_args.kwargs["mode"], run.call_args.kwargs["fallback_to_local"]),
                             ("local_model", False))

    def test_浓度切换持久化与流式吐字及换个说法重译(self):
        app = self.app
        self.until(lambda: "local_model" in app.environments)
        self.assertEqual(app.aggressiveness.get(), "standard")
        app.intensity_plates["ruthless"].invoke()
        self.assertEqual(app.aggressiveness.get(), "ruthless")
        self.assertEqual(storage.load_settings(self.directory, desktop=True)["aggressiveness"], "ruthless")

        seen_calls = []

        def streaming_translate(text, **options):
            seen_calls.append(options)
            local_opts = options.get("local_model_options") or {}
            cb = local_opts.get("on_stream")
            if cb:
                cb("初步草稿")
            res = fake_local_model_translate(text, **options)
            res["meta"]["genTps"] = 58.6
            return res

        with patch("longyu.gui.translate_request", side_effect=streaming_translate):
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(lambda: app.result and app.active is None)
            self.assertEqual(seen_calls[-1]["aggressiveness"], "ruthless")
            self.assertIn("58.6 t/s", app.status.caption)
            self.assertFalse(app.rephrase_button.instate(["disabled"]))

            app.rephrase_button.invoke()
            self.until(lambda: len(seen_calls) == 2 and app.active is None)
            re_opts = seen_calls[-1]["local_model_options"]
            self.assertEqual(re_opts["temperature"], 0.68)
            self.assertEqual(re_opts["presence_penalty"], 0.25)
            self.assertIsInstance(re_opts["seed"], int)

    def test_最小窗口状态比例与复制按钮均可见(self):
        app, px = self.app, self.app.theme.px
        self.root.geometry(f"{px(820)}x{px(540)}")
        with patch("longyu.gui.translate_request", side_effect=fake_local_model_translate):
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(lambda: app.result)
        caption = app.status.itemcget(app.status.find_all()[-1], "text")
        self.assertIn(f"+{app.result['metrics']['expansionRatio']}%", caption)
        self.assertLessEqual(app.status.winfo_rootx() + app.status.winfo_width(), app.copy_button.winfo_rootx())
        self.assertTrue(app.copy_button.winfo_ismapped())

    def test_一键互换立即反向回译且保留原句(self):
        app = self.app
        with patch("longyu.gui.translate_request", side_effect=fake_local_model_translate):
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(lambda: app.result)
            dragon = app.result["translatedText"]
            app.swap_button.invoke()
            self.until(lambda: app.result and app.result["direction"] == "to_plain")
            self.assertEqual((app.source, app.direction.get(), app.result["translatedText"]), (dragon, "to_plain", PLAIN))
            app.swap_button.invoke()
            self.until(lambda: app.result and app.result["direction"] == "to_dragon")
            self.assertEqual((app.source, app.direction.get(), app.result["direction"]), (PLAIN, "to_dragon", "to_dragon"))
            self.assertEqual(app.notice.get(), "已互换方向")

    def test_方向铭牌与键盘快捷键翻译(self):
        app = self.app
        with patch("longyu.gui.translate_request", side_effect=fake_local_model_translate) as translate:
            app.plates["auto"].focus_force()
            app.plates["auto"].event_generate("<Right>")
            self.root.update()
            self.assertIs(self.root.focus_get(), app.plates["to_plain"])
            self.assertTrue(app.plates["to_plain"].selected)
            app.set_source(DRAGON)
            self.root.update()
            translate.assert_not_called()
            app.editor.focus_force()
            app.editor.event_generate("<Control-Return>")
            self.until(lambda: app.result)
            self.assertEqual((app.source, app.result["translatedText"]), (DRAGON, "周五交稿。"))

    def test_日夜主题跟随文本弹窗并可保存(self):
        app = self.app
        for name in ("night", "day"):
            app.theme_button.invoke()
            self.assertEqual(app.theme.colors, PALETTES[name])
            self.assertEqual(app.editor.cget("bg"), PALETTES[name]["card"])
            d = app.open_settings()
            self.assertEqual(d.window.cget("bg"), PALETTES[name]["paper"])
            self.assertIs(app.open_settings(), d)
            d.window.focus_force()
            d.window.event_generate("<Escape>")
            self.root.update()
            self.assertIsNone(app.dialog)
            self.assertEqual(storage.load_settings(self.directory)["theme"], name)

    def test_设置窗口仅保留本地小模型并展示GPU与切换模型(self):
        app = self.app
        self.assertEqual(list(ENGINES.keys()), ["local_model"])
        d = app.open_settings()
        self.until(lambda: "local_model" in app.environments)
        self.assertFalse(hasattr(d, "radios"))
        self.assertFalse(hasattr(d, "fallback_check"))
        self.assertIn("AMD Radeon RX 9070 XT", d.probe_status.cget("text"))
        self.assertEqual(d.model_box.cget("values"), ("甲.gguf", "乙.gguf"))
        self.assertIn("自动优选", d.device_box.cget("values")[0])
        self.assertIn("纯 CPU", d.device_box.cget("values")[-1])
        d.local_name.set("乙.gguf")
        d.compute_device_label.set(d.device_box.cget("values")[-1])
        d.rescan.invoke()
        self.until(lambda: self.gguf.call_count == 2 and "local_model" in app.environments)
        d.compute_device_label.set(d.device_box.cget("values")[-1])
        d.save_button.invoke()
        self.until(lambda: "local_model" in app.environments)
        self.assertEqual((app.pill.caption, app.settings["local_model_path"], app.settings["compute_device"]),
                         ("内置小模型 · GPU", "乙.gguf", "cpu"))
        saved = storage.load_settings(self.directory, desktop=True)
        self.assertEqual((saved["mode"], saved["local_model_path"], saved["compute_device"], saved["fallback_to_local"]),
                         ("local_model", "乙.gguf", "cpu", False))

    def test_缺少离线文件提示清晰且不回退其他引擎(self):
        app = self.app
        self.until(lambda: "local_model" in app.environments)
        self.gguf.return_value = {"available": False, "runtimePath": None, "models": [], "defaultModelName": None,
                                  "acceleration": "cpu", "accelerationLabel": ""}
        d = app.open_settings()
        d.rescan.invoke()
        self.until(lambda: self.gguf.call_count == 2 and "local_model" in app.environments)
        self.assertIn(MODEL_HINT, [w.cget("text") for w in d.details.winfo_children()])
        d.save_button.invoke()
        self.assertFalse(app.pill.ready)
        self.assertEqual(app.pill.caption, "内置小模型")
        app.set_source(DRAGON)
        with patch("longyu.gui.translate_request", side_effect=ProviderError("config", "未找到语言模型")):
            app.go.invoke()
            self.until(lambda: app.active is None and app.notice.get())
        self.assertIsNone(app.result)
        self.assertIn("未找到语言模型", app.notice.get())

    def test_本地小模型需手动触发且不会重复推理(self):
        app = self.app
        entered, release = threading.Event(), threading.Event()
        def slow(text, **options):
            entered.set()
            release.wait(4)
            return fake_local_model_translate(text, **options)
        with patch("longyu.gui.translate_request", side_effect=slow) as translate:
            app.set_source(PLAIN)
            self.assertNotIn("debounce", app.timers)
            translate.assert_not_called()
            app.go.invoke()
            self.until(entered.is_set)
            app.translate()
            self.root.update()
            self.assertTrue(app.go.instate(["disabled"]) and app.stop_button.winfo_ismapped())
            self.assertRegex(app.go.cget("text"), r"翻译中 \d+\.\ds")
            release.set()
            self.until(lambda: app.result and app.active is None)
            self.assertEqual(translate.call_count, 1)
            self.assertEqual(translate.call_args.kwargs["mode"], "local_model")

    def test_取消或编辑后晚到的译文无法覆盖新稿(self):
        app = self.app
        for edit in (False, True):
            release, entered = threading.Event(), threading.Event()
            events = []
            def late(text, cancel_event, **options):
                events.append(cancel_event)
                entered.set()
                release.wait(4)
                return fake_local_model_translate(text, **options)
            with patch("longyu.gui.translate_request", side_effect=late):
                app.set_source(DRAGON)
                app.go.invoke()
                self.until(entered.is_set)
                if edit:
                    app.set_source(PLAIN)
                else:
                    app.editor.focus_force()
                    app.editor.event_generate("<Escape>")
                self.assertTrue(events[0].is_set())
                self.assertIsNone(app.active)
                release.set()
                self.until(lambda: not app.workers and app.mailbox.empty())
            self.assertIsNone(app.result)
            app.clear()

    def test_取消小模型热状态保活且冷加载取消才释放(self):
        app = self.app
        # 1. 模型尚未加载完成时取消：释放半途进程并等释放完再开始下一次
        self.runtime.is_loaded = False
        entered, stopped, release = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def stop():
            stopped.set()
            release.wait(4)
        self.runtime.stop.side_effect = stop
        def first(text, cancel_event, **options):
            entered.set()
            cancel_event.wait(4)
            return fake_local_model_translate(text, **options)
        app.set_source(DRAGON)
        with patch("longyu.gui.translate_request", side_effect=first):
            app.go.invoke()
            self.until(entered.is_set)
            app.stop_button.invoke()
            self.until(stopped.is_set)
        self.assertIsNone(app.active)
        with patch("longyu.gui.translate_request", side_effect=fake_local_model_translate) as next_run:
            app.go.invoke()
            next_run.assert_not_called()
            release.set()
            self.until(lambda: app.result)
        next_run.assert_called_once()
        self.runtime.stop.assert_called_once()

        # 2. 热模型已加载时取消：仅中断请求，不杀 llama-server，避免下次 10 秒冷启动
        self.runtime.is_loaded = True
        self.runtime.stop.reset_mock()
        entered2 = threading.Event()
        def second(text, cancel_event, **options):
            entered2.set()
            cancel_event.wait(4)
            return fake_local_model_translate(text, **options)
        with patch("longyu.gui.translate_request", side_effect=second):
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(entered2.is_set)
            app.stop_button.invoke()
            self.until(lambda: app.active is None)
        self.runtime.stop.assert_not_called()

    def test_关闭窗口异步终止在途任务并等候运行时释放(self):
        app = self.app
        entered, cancelled, stopping, release = (threading.Event() for _ in range(4))
        self.addCleanup(release.set)
        threads = []
        def waiting(text, cancel_event, **options):
            entered.set()
            if cancel_event.wait(4):
                cancelled.set()
            return fake_local_model_translate(text, **options)
        def stop():
            threads.append(threading.get_ident())
            stopping.set()
            release.wait(4)
        self.runtime.stop.side_effect = stop
        with patch("longyu.gui.translate_request", side_effect=waiting):
            app.set_source(PLAIN)
            app.go.invoke()
            self.until(entered.is_set)
            self.root.tk.call(self.root.protocol("WM_DELETE_WINDOW"))
            self.until(lambda: stopping.is_set() and cancelled.is_set())
            self.assertEqual(self.root.state(), "withdrawn")
            self.assertNotEqual(threads, [threading.get_ident()])
            release.set()
            self.until(lambda: not self.root.tk.call("info", "commands", "."))
        self.runtime.stop.assert_called_once()
        self.assertTrue((self.directory / "settings.json").is_file())

    def test_有运行时缺模型时自动弹下载窗并支持8线程下载与暂停(self):
        self.app.close()
        self.until(lambda: not self.root.tk.call("info", "commands", "."))
        models_dir = self.directory / "models"
        missing_env = {
            "available": False,
            "runtimePath": "测试/runtime/llama-server.exe",
            "modelsDir": str(models_dir),
            "models": [],
            "defaultModelName": None,
            "acceleration": "cpu",
            "accelerationLabel": "纯 CPU",
        }
        ready_env = dict(GGUF, modelsDir=str(models_dir), defaultModelName="qwen3.5-9b-longyu-q4_k_m.gguf",
                         models=[{"name": "qwen3.5-9b-longyu-q4_k_m.gguf"}])
        self.gguf.return_value = missing_env

        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def fake_download(dest_dir, *, mirror_prefix="", manifest_url="", cancel_event=None, progress_cb=None):
            entered.set()
            if progress_cb:
                progress_cb({
                    "stage": "8 线程下载 9B 模型（分片 1/4）",
                    "downloadedBytes": 512 * 1024 * 1024,
                    "totalBytes": 2048 * 1024 * 1024,
                    "percent": 25,
                    "speedBytesPerSec": 25 * 1024 * 1024,
                    "activeThreads": 8,
                    "partIndex": 1,
                    "partCount": 4,
                })
            release.wait(4)
            if cancel_event and cancel_event.is_set():
                from longyu.model_downloader import DownloadCancelled
                raise DownloadCancelled("已暂停下载，下次将继续断点续传。")
            self.gguf.return_value = ready_env
            return Path(dest_dir) / "qwen3.5-9b-longyu-q4_k_m.gguf"

        with patch("longyu.gui.download_model_from_github", side_effect=fake_download) as dl:
            self.open_window()
            app = self.app
            self.until(lambda: app.dialog is not None and "local_model" in app.environments)
            self.assertEqual(app.pill.caption, "内置小模型 · 需下载模型")
            d = app.dialog
            self.assertIsNotNone(d.preset_box)
            self.assertIsNotNone(d.mirror_box)
            self.assertEqual(d.download_button.cget("text"), "8 线程下载 9B 模型")

            # 切镜像后点下载，验证进度同步与暂停
            d.mirror_name.set(d.mirror_box.cget("values")[1])
            d.download_button.invoke()
            self.until(lambda: entered.is_set() and app.download_info and app.download_info["percent"] == 25)
            self.assertIn("下载中 25%", app.pill.caption)
            self.assertEqual(d.download_button.cget("text"), "暂停下载")
            self.assertIn("8 线程", d.download_status.get())

            d.download_button.invoke()
            release.set()
            self.until(lambda: app.download_cancel is None)
            self.assertIn("已暂停下载", app.notice.get())

            # 再次点击完成下载并自动刷新就绪状态
            entered.clear()
            release.set()
            d.download_button.invoke()
            self.until(lambda: app.download_cancel is None and app.environments.get("local_model", {}).get("available"))
            self.assertEqual(dl.call_count, 2)
            self.assertEqual(dl.call_args.kwargs["mirror_prefix"], "https://gh-proxy.com/")
            self.assertIn("models-v8-9b", dl.call_args.kwargs["manifest_url"])
            self.assertEqual(app.pill.caption, "内置小模型 · GPU")
            self.assertEqual(app.settings["local_model_path"], "qwen3.5-9b-longyu-q4_k_m.gguf")
