"""白龙双向翻译工作台。所有窗口、文本和剪贴板操作均在 Tk 主线程中完成。"""

from contextlib import suppress
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import threading
import time
import tkinter as tk
from tkinter import ttk

from . import APP_NAME, storage
from .ai_providers import ProviderError, translate_request
from .engine import DIRECTIONS, INTENSITIES, count_characters
from .gui_theme import DeskTheme, Ornament, Plaque, asset_path, badge_image, button, enable_high_dpi, frame, label
from .local_model import detect_local_model_environment, get_local_model_runtime
from .model_downloader import (
    DEFAULT_MANIFEST_URL,
    MIRROR_OPTIONS,
    MODEL_PRESETS,
    DownloadCancelled,
    DownloadError,
    download_backend_runtime,
    download_model_from_github,
)
from .report import DIRECTION_NAMES, STYLE_NAMES_BY_DIRECTION


SOURCE_HINT = "粘贴 GPT 的话，或输入一句大白话……（自动识别方向，Ctrl+Enter 翻译）"
ENGINE_NAMES = {"local_model": "内置小模型"}
INTENSITY_LABELS = {"gentle": "轻度", "standard": "标准", "ruthless": "满级"}
_RNG = random.SystemRandom()


def _probe(mailbox, mode="local_model", force=False, compute_device="auto"):
    try:
        try:
            environment = detect_local_model_environment(
                probe_devices=True, force_probe=force, compute_device=compute_device
            )
        except TypeError:
            environment = detect_local_model_environment(probe_devices=True, force_probe=force)
    except Exception:
        environment = {"available": False, "models": [], "reason": "探测未完成，请重新检测。"}
    mailbox.put(("probe", mode, environment))


def _translate(mailbox, event, source, options, stopping):
    try:
        if stopping is not None:
            stopping.join()
        if event.is_set():
            return
        run_options = dict(options)
        local_opts = dict(run_options.get("local_model_options") or {})
        local_opts["on_stream"] = lambda partial: (
            None if event.is_set() else mailbox.put(("stream", event, partial))
        )
        run_options["local_model_options"] = local_opts
        result = translate_request(source, cancel_event=event, **run_options)
    except ProviderError as exc:
        mailbox.put(("error", event, str(exc)))
    except Exception:
        mailbox.put(("error", event, "引擎未能完成翻译，请检查引擎设置。"))
    else:
        mailbox.put(("result", event, result))


def _stop_model():
    get_local_model_runtime().stop()


def _download_model(mailbox, event, models_dir, mirror_prefix, manifest_url=DEFAULT_MANIFEST_URL):
    try:
        path = download_model_from_github(
            models_dir,
            mirror_prefix=mirror_prefix,
            manifest_url=manifest_url,
            cancel_event=event,
            progress_cb=lambda info: mailbox.put(("download_progress", event, info)),
        )
    except DownloadCancelled as exc:
        mailbox.put(("download_cancelled", event, str(exc)))
    except DownloadError as exc:
        mailbox.put(("download_error", event, str(exc)))
    except Exception as exc:
        mailbox.put(("download_error", event, f"模型下载失败：{exc}"))
    else:
        mailbox.put(("download_done", event, str(path)))


def _download_runtime(mailbox, event, runtime_dir, backend, mirror_prefix, gpu_names=None):
    try:
        path = download_backend_runtime(
            runtime_dir,
            backend,
            gpu_names=gpu_names,
            mirror_prefix=mirror_prefix,
            cancel_event=event,
            progress_cb=lambda info: mailbox.put(("download_progress", event, info)),
        )
    except DownloadCancelled as exc:
        mailbox.put(("download_cancelled", event, str(exc)))
    except DownloadError as exc:
        mailbox.put(("download_error", event, str(exc)))
    except Exception as exc:
        mailbox.put(("download_error", event, f"加速运行时下载失败：{exc}"))
    else:
        mailbox.put(("runtime_download_done", event, (backend, str(path))))


class Workbench:
    def __init__(self, root, data_dir=None):
        self.root, self.data_dir = root, data_dir
        startup_error = ""
        try:
            self.settings = storage.load_settings(data_dir, desktop=True)
        except OSError as exc:
            self.settings = storage.DESKTOP_DEFAULTS.copy()
            startup_error = str(exc)
        self.theme = DeskTheme(root)
        self.theme.apply(self.settings["theme"])
        self.direction = tk.StringVar(root, "auto")
        saved_intensity = self.settings.get("aggressiveness", "standard")
        self.aggressiveness = tk.StringVar(root, saved_intensity if saved_intensity in INTENSITIES else "standard")
        self.count = tk.StringVar(root, "0 字")
        self.notice = tk.StringVar(root)
        self.notice_ink = "muted"
        self.source = ""
        self.result = self.active = self.stopping = self.dialog = None
        self.closing = False
        self.workers = []
        self.mailbox = SimpleQueue()
        self.environments = {}
        self.probing = set()
        self.timers = {}
        self.download_cancel = None
        self.download_info = None
        self.download_error = ""
        self.download_mirror_label = MIRROR_OPTIONS[0][0]
        self.download_preset_label = MODEL_PRESETS[0]["label"]
        self._missing_model_prompted = False
        self._last_idle_check = time.monotonic()

        root.title(APP_NAME)
        px = self.theme.px
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        min_w = px(820) if sw >= px(820) else round(sw * .9)
        min_h = px(540) if sh >= px(540) else round(sh * .9)
        w = max(min_w, min(px(1080), round(sw * .9)))
        h = max(min_h, min(px(700), round(sh * .9)))
        root.minsize(min_w, min_h)
        root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
        with suppress(tk.TclError):
            root.iconbitmap(default=str(asset_path("app_icon.ico")))
        self.seal = badge_image(root, self.theme.scale)
        self.page = frame(root, "Paper", padding=(px(26), px(20), px(26), px(13)))
        self.page.pack(fill="both", expand=True)
        self.page.columnconfigure(0, weight=1)
        self.page.rowconfigure(2, weight=1)
        self._header()
        self._controls()
        self.panes = ttk.Panedwindow(self.page, orient="horizontal")
        self.panes.grid(row=2, column=0, sticky="nsew")
        self._card(True)
        self._card(False)
        self.panes.bind("<Configure>", self._initial_sash)
        self._footer()
        self._wire_shortcuts()
        self._paint()
        self._show_result(None)
        self._sync_source()
        self._ensure_probe("local_model")
        self._later("mail", 35, self._poll)
        self.need_focus = True
        root.bind("<Map>", self._mapped, add=True)
        root.bind("<Destroy>", self._destroyed, add=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.editor.focus_set()
        if startup_error:
            self.toast(startup_error, gentle=True)

    def _header(self):
        px = self.theme.px
        row = frame(self.page, "Paper")
        row.grid(row=0, column=0, sticky="ew")
        row.columnconfigure(4, weight=1)
        label(row, surface="Paper", image=self.seal).grid(row=0, column=0, padx=(0, px(12)))
        self.rule_left = Ornament(row, self.theme, "left", 25)
        self.rule_left.grid(row=0, column=1)
        label(row, APP_NAME, "Title", "Paper").grid(row=0, column=2, padx=px(8))
        self.rule_right = Ornament(row, self.theme, "right", 32)
        self.rule_right.grid(row=0, column=3, columnspan=2, sticky="ew", padx=(0, px(17)))
        self.pill = Plaque(row, self.theme, "engine", command=self.open_settings)
        self.pill.grid(row=0, column=5)
        self.theme_button = button(row, "", self.toggle_theme, "Nav")
        self.theme_button.grid(row=0, column=6, padx=(px(6), 0))

    def _controls(self):
        px = self.theme.px
        row = frame(self.page, "Paper")
        row.grid(row=1, column=0, sticky="ew", pady=(px(22), px(16)))
        self.plates = {}
        for i, key in enumerate(DIRECTIONS):
            plate = Plaque(row, self.theme, "direction", DIRECTION_NAMES[key],
                           lambda name=key: self.set_direction(name))
            plate.pack(side="left", padx=(0, px(4)))
            self.plates[key] = plate
            for sequence, step in (("<Left>", -1), ("<Right>", 1)):
                target = DIRECTIONS[(i + step) % len(DIRECTIONS)]
                plate.bind(sequence, lambda e, name=target: self._focus_plate(name))
        self.swap_button = button(row, "⇄ 互换", self.swap, "Nav")
        self.swap_button.pack(side="left", padx=(px(5), px(8)))
        frame(row, "Border", width=1).pack(side="left", fill="y", pady=px(5), padx=(0, px(8)))
        self.intensity_plates = {}
        for key in INTENSITIES:
            plate = Plaque(row, self.theme, "intensity", INTENSITY_LABELS[key],
                           lambda level=key: self.set_aggressiveness(level))
            plate.pack(side="left", padx=(0, px(3)))
            self.intensity_plates[key] = plate
        self.go = button(row, "翻译", self.translate, "Action")
        self.go.pack(side="right")
        self.stop_button = button(row, "取消", self.cancel, "Cancel")

    def _card(self, editable):
        px = self.theme.px
        border = frame(self.panes, "Border", padding=1)
        self.panes.add(border, weight=1)
        card = frame(border, padding=(px(16), px(13), px(16), px(13)))
        card.pack(fill="both", expand=True)
        card.columnconfigure(0, weight=1)
        card.rowconfigure(2, weight=1)
        head = frame(card)
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(1, weight=1)
        label(head, "◇ 原文" if editable else "◇ 译文", "Heading").grid(row=0, column=0, sticky="w")
        if editable:
            label(head, textvariable=self.count, kind="Small").grid(row=0, column=1, sticky="w", padx=px(9))
            self.paste_button = button(head, "粘贴", self.paste)
            self.paste_button.grid(row=0, column=2)
            self.clear_button = button(head, "清空", self.clear)
            self.clear_button.grid(row=0, column=3)
        else:
            self.status = Plaque(head, self.theme, "status")
            self.status.grid(row=0, column=1, sticky="w", padx=px(6))
            self.rephrase_button = button(head, "换个说法", self.rephrase)
            self.rephrase_button.grid(row=0, column=2, padx=(0, px(4)))
            self.copy_button = button(head, "复制", self.copy_translation, "Copy")
            self.copy_button.grid(row=0, column=3)
        frame(card, "Border", height=1).grid(row=1, column=0, sticky="ew", pady=(px(11), px(6)))
        body = frame(card)
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        text = tk.Text(body, width=1, height=1, wrap="char", undo=editable, maxundo=100,
                       font=(self.theme.family, 12), padx=px(3), pady=px(7), insertwidth=px(1.5),
                       spacing1=3, spacing2=3, spacing3=6, relief="flat", bd=0, highlightthickness=0,
                       state="normal" if editable else "disabled", takefocus=True)
        text.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        bar.grid(row=0, column=1, sticky="ns")
        bar.grid_remove()

        def scroll(first, last):
            bar.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                bar.grid_remove()
            else:
                bar.grid()

        text.configure(yscrollcommand=scroll)
        if editable:
            self.editor = text
            self.source_hint = label(text, SOURCE_HINT, "Hint", justify="left", anchor="nw")
            self.source_hint.bind("<Button-1>", lambda e: text.focus_set())
            text.bind("<Configure>", lambda e: self.source_hint.configure(wraplength=max(1, e.width - px(14))))
            text.bind("<<Modified>>", self._edited)
        else:
            self.output = text
            self.output_hint = label(text, "译文将显示在这里", "Hint")

    def _footer(self):
        px = self.theme.px
        self.rule_bottom = Ornament(self.page, self.theme, "middle")
        self.rule_bottom.grid(row=3, column=0, sticky="ew", pady=(px(9), px(2)))
        row = frame(self.page, "Paper")
        row.grid(row=4, column=0, sticky="ew")
        row.columnconfigure(1, weight=1)
        label(row, "Ctrl+Enter 翻译 · Ctrl+Shift+C 复制译文 · Esc 取消", "Small", "Paper").grid(row=0, column=0)
        self.notice_label = label(row, kind="Small", surface="Paper", textvariable=self.notice, anchor="e")
        self.notice_label.grid(row=0, column=1, sticky="ew", padx=(px(12), 0))

    def _wire_shortcuts(self):
        for key, action in (("<Control-Return>", self.translate), ("<Control-KP_Enter>", self.translate),
                            ("<Control-Shift-C>", self.copy_translation), ("<Escape>", self.cancel)):
            def invoke(event, callback=action):
                callback()
                return "break"
            # 在文本类处理回车或复制选区前先处理工作台快捷键。
            for widget in (self.editor, self.output, self.root):
                widget.bind(key, invoke)
        for widget in (self.editor, self.output):
            widget.bind("<Tab>", lambda e: self._tab(e.widget, False))
            widget.bind("<Shift-Tab>", lambda e: self._tab(e.widget, True))

    @staticmethod
    def _tab(widget, backward):
        (widget.tk_focusPrev() if backward else widget.tk_focusNext()).focus_set()
        return "break"

    def _initial_sash(self, event):
        if event.width > 2:
            self.panes.unbind("<Configure>")
            self.panes.sashpos(0, event.width // 2 - self.theme.px(7))

    def _mapped(self, event):
        if event.widget is self.root:
            self.theme.titlebar(self.root)
            if self.need_focus:
                self.need_focus = False
                self._later("focus", 0, self.editor.focus_force)

    def _later(self, key, ms, callback):
        self._unschedule(key)
        def run():
            self.timers.pop(key, None)
            callback()
        self.timers[key] = self.root.after(ms, run)

    def _unschedule(self, key):
        job = self.timers.pop(key, None)
        if job is not None:
            self.root.after_cancel(job)

    def _paint(self):
        for rule in (self.rule_left, self.rule_right, self.rule_bottom):
            rule.draw()
        self.theme.text_colors(self.editor)
        self.theme.text_colors(self.output)
        self.theme_button.configure(text="夜间" if self.theme.name == "day" else "日间")
        self.notice_label.configure(foreground=self.theme.colors[self.notice_ink])
        self._draw_direction()
        self._draw_intensity()
        self._draw_engine()
        self.status.draw()
        self.theme.titlebar(self.root)
        if self.dialog is not None:
            self.dialog.apply_theme()

    def _draw_direction(self):
        for key, plate in self.plates.items():
            plate.selected = key == self.direction.get()
            plate.draw()

    def _draw_intensity(self):
        for key, plate in self.intensity_plates.items():
            plate.selected = key == self.aggressiveness.get()
            plate.draw()

    def set_aggressiveness(self, level):
        if level in INTENSITIES and level != self.aggressiveness.get():
            self.aggressiveness.set(level)
            self._save({"aggressiveness": level})
            self._draw_intensity()
            self.toast(f"已切换叠甲/脱水浓度：{INTENSITY_LABELS[level]}")

    def _draw_engine(self):
        env = self.environments.get("local_model", {})
        ready = bool(env.get("available"))
        caption = ENGINE_NAMES["local_model"]
        if self.download_cancel is not None:
            pct = int((self.download_info or {}).get("percent") or 0)
            caption += f" · 下载中 {pct}%"
        elif ready:
            backend_label = env.get("backendLabel")
            if backend_label:
                caption += f" · {backend_label}"
            else:
                accel = env.get("acceleration")
                if accel == "gpu":
                    caption += " · GPU"
                elif accel == "cpu":
                    caption += " · CPU"
        elif env.get("runtimePath") and not env.get("models"):
            caption += " · 需下载模型"
        self.pill.ready = ready
        self.pill.set_caption(caption)

    def _save(self, changes):
        try:
            storage.save_settings(changes, self.data_dir, desktop=True)
        except (OSError, ValueError) as exc:
            self.toast(str(exc), gentle=True)
            return False
        self.settings.update(changes)
        return True

    def toggle_theme(self):
        name = "night" if self.theme.name == "day" else "day"
        if self._save({"theme": name}):
            self.theme.apply(name)
            self._paint()

    def open_settings(self):
        from .gui_dialogs import EngineDialog
        if self.dialog is None:
            self.dialog = EngineDialog(self)
        self.dialog.window.lift()
        return self.dialog

    def start_model_download(self, mirror_label=None, preset_label=None):
        if self.closing or self.download_cancel is not None:
            return
        mirror_map = dict(MIRROR_OPTIONS)
        if mirror_label in mirror_map:
            self.download_mirror_label = mirror_label
        mirror_prefix = mirror_map.get(self.download_mirror_label, "")
        preset_map = {item["label"]: item for item in MODEL_PRESETS}
        if preset_label in preset_map:
            self.download_preset_label = preset_label
        preset = preset_map.get(self.download_preset_label, MODEL_PRESETS[0])
        manifest_url = preset["manifestUrl"]
        env = self.environments.get("local_model") or {}
        models_dir = env.get("modelsDir")
        if not models_dir:
            models_dir = detect_local_model_environment(probe_devices=False).get("modelsDir") or "models"
        event = threading.Event()
        self.download_cancel = event
        self.download_error = ""
        self.download_info = {
            "stage": f"正在准备 8 线程下载 {preset['short']} 模型…",
            "downloadedBytes": 0,
            "totalBytes": 0,
            "percent": 0,
            "speedBytesPerSec": 0,
            "activeThreads": 0,
        }
        self._draw_engine()
        if self.dialog is not None:
            self.dialog.update_download_state()
        self._spawn(_download_model, self.mailbox, event, models_dir, mirror_prefix, manifest_url)

    def start_runtime_download(self, backend, mirror_label=None):
        if self.closing or self.download_cancel is not None:
            return
        mirror_map = dict(MIRROR_OPTIONS)
        if mirror_label in mirror_map:
            self.download_mirror_label = mirror_label
        mirror_prefix = mirror_map.get(self.download_mirror_label, "")
        env = self.environments.get("local_model") or {}
        runtime_dir = env.get("runtimeDir")
        if not runtime_dir:
            runtime_dir = detect_local_model_environment(probe_devices=False).get("runtimeDir") or "runtime"
        label_name = "CUDA" if backend == "cuda" else "ROCm"
        event = threading.Event()
        self.download_cancel = event
        self.download_error = ""
        self.download_info = {
            "stage": f"正在准备 8 线程下载 {label_name} 加速运行时…",
            "downloadedBytes": 0,
            "totalBytes": 0,
            "percent": 0,
            "speedBytesPerSec": 0,
            "activeThreads": 0,
        }
        self._draw_engine()
        if self.dialog is not None:
            self.dialog.update_download_state()
        gpu_names = [d.get("name", "") for d in (env.get("gpuDevices") or ()) if d.get("name")]
        self._spawn(_download_runtime, self.mailbox, event, runtime_dir, backend, mirror_prefix, gpu_names)

    def cancel_model_download(self):
        if self.download_cancel is not None:
            self.download_cancel.set()

    def apply_settings(self, changes):
        changes = {k: v for k, v in changes.items() if v != self.settings.get(k)}
        release = "local_model_path" in changes or "compute_device" in changes
        if not self._save(changes):
            return False
        if changes:
            self._invalidate(release_model=release)
            self._show_result(None)
            self._ensure_probe("local_model", force=True)
        self.toast("模型设置已保存")
        return True

    def _ensure_probe(self, mode="local_model", force=False):
        if mode != "local_model" or mode in self.probing:
            return
        if not force and mode in self.environments:
            return
        self.probing.add(mode)
        self.environments.pop(mode, None)
        self._draw_engine()
        compute_device = self.settings.get("compute_device", "auto")
        self._spawn(_probe, self.mailbox, mode, force, compute_device)

    def _focus_plate(self, name):
        self.set_direction(name)
        self.plates[name].focus_set()
        return "break"

    def set_direction(self, name):
        if name != self.direction.get():
            self.direction.set(name)
            self._invalidate()
            self._draw_direction()
            self._show_result(None)

    def _sync_source(self):
        px = self.theme.px
        if self.source:
            self.source_hint.place_forget()
        else:
            self.source_hint.place(x=px(7), y=px(7)+3, relwidth=1, width=-px(11))
        self.count.set(f"{count_characters(self.source)} 字")
        self.clear_button.state(["!disabled"] if self.source else ["disabled"])
        self.go.state(["!disabled"] if self.active is None else ["disabled"])

    def _edited(self, event=None):
        if self.closing or not self.editor.edit_modified():
            return
        self.editor.edit_modified(False)
        value = self.editor.get("1.0", "end-1c")
        if value != self.source:
            self.source = value
            self._invalidate()
            self._sync_source()
            self._show_result(None)

    def set_source(self, value):
        self.editor.replace("1.0", "end-1c", value)
        self.editor.mark_set("insert", "end-1c")
        self._edited()

    def clear(self):
        self.set_source("")
        self.editor.focus_set()

    def paste(self):
        try:
            value = self.root.clipboard_get()
        except tk.TclError:
            self.toast("剪贴板中没有可粘贴的文字", gentle=True)
            return
        self.set_source(value.replace("\r\n", "\n").replace("\r", "\n"))
        self.editor.focus_set()

    def translate(self):
        self._edited()
        if self.closing or self.active is not None:
            return
        if not self.source.strip():
            self.editor.focus_set()
            self.toast("请先输入或粘贴原文")
            return
        if self.download_cancel is not None:
            self.toast("模型正在后台下载中，完成后即可翻译", gentle=True)
            self.open_settings()
            return
        env = self.environments.get("local_model")
        if env and env.get("runtimePath") and not env.get("models"):
            self.toast("未检测到本地模型，请先 8 线程下载模型", gentle=True)
            self.open_settings()
            return
        self._start_translation(rephrase=False)

    def rephrase(self):
        self._edited()
        if self.closing or self.active is not None:
            return
        if not self.source.strip():
            self.toast("请先输入或粘贴原文")
            return
        self.toast("正在换一种叠甲方式重译…")
        self._start_translation(rephrase=True)

    def _start_translation(self, *, rephrase=False):
        params = self.settings | {
            "direction": self.direction.get(),
            "style": "auto",
            "aggressiveness": self.aggressiveness.get(),
            "mode": "local_model",
            "fallback_to_local": False,
        }
        options = storage.translation_options(params, (), "local_model")
        if rephrase:
            local_opts = dict(options.get("local_model_options") or {})
            local_opts["temperature"] = 0.68
            local_opts["presence_penalty"] = 0.25
            local_opts["seed"] = _RNG.randint(1, 2_000_000_000)
            options["local_model_options"] = local_opts
        self.active = threading.Event()
        self.active_mode = "local_model"
        self.started = time.monotonic()
        self._draw_engine()
        self.go.state(["disabled"])
        self.swap_button.state(["disabled"])
        self.rephrase_button.state(["disabled"])
        self.stop_button.pack(side="right", padx=(0, self.theme.px(7)))
        self._show_streaming("")
        self._elapsed()
        self._spawn(_translate, self.mailbox, self.active, self.source, options, self.stopping)

    def _show_streaming(self, partial):
        self.output.configure(state="normal")
        self.output.replace("1.0", "end-1c", partial)
        self.output.configure(state="disabled")
        if partial:
            self.output_hint.place_forget()
            self.output.yview_moveto(1.0)
            self.status.set_caption(f"实时生成中 · {count_characters(partial)} 字")
            self.status.grid()
        else:
            self.status.set_caption("加载/思考中…")
            self.status.grid()

    def _elapsed(self):
        self.go.configure(text=f"翻译中 {time.monotonic() - self.started:.1f}s")
        self._later("elapsed", 100, self._elapsed)

    def _idle(self):
        self.active = None
        self._unschedule("elapsed")
        self.go.configure(text="翻译")
        self.stop_button.pack_forget()
        self.go.state(["!disabled"])
        self.swap_button.state(["!disabled"] if self.result else ["disabled"])
        self.rephrase_button.state(["!disabled"] if self.result else ["disabled"])
        self._draw_engine()

    def _invalidate(self, *, release_model=False):
        if self.active is not None:
            self.active.set()
            # 仅当模型尚未加载完成时终止半途进程；热模型保持常驻以避免下次 10 秒冷启动。
            runtime = get_local_model_runtime()
            if getattr(runtime, "is_loaded", False) is not True:
                release_model = True
            self._idle()
        if release_model:
            self._release_model()

    def cancel(self):
        if self.active is not None:
            self._invalidate()
            if not self.result:
                self._show_result(None)
            self.toast("已取消翻译", gentle=True)

    def release_vram_now(self):
        self._invalidate(release_model=True)
        self.toast("已释放显存中的本地模型", gentle=True)
        if self.dialog is not None:
            self.dialog.update_environment("local_model")

    def _show_result(self, result):
        self.result = result
        text = result["translatedText"] if result else ""
        self.output.configure(state="normal")
        self.output.replace("1.0", "end-1c", text)
        self.output.configure(state="disabled")
        self.output.yview_moveto(0)
        if text:
            self.output_hint.place_forget()
            direction, metrics = result["direction"], result["metrics"]
            caption = ("已识别：" if self.direction.get() == "auto" else "") + DIRECTION_NAMES[direction]
            if direction == "to_dragon":
                caption += f" · {STYLE_NAMES_BY_DIRECTION[direction][result['style']]} · +{metrics['expansionRatio']}%"
            else:
                caption += f" · 脱水 {metrics['compressionRatio']}%"
            meta = result.get("meta") or {}
            backend_tag = meta.get("backendLabel")
            gen_tps = meta.get("genTps")
            if backend_tag and isinstance(gen_tps, (int, float)) and gen_tps > 0.1:
                caption += f" · {backend_tag} {gen_tps:.1f} t/s"
            elif isinstance(gen_tps, (int, float)) and gen_tps > 0.1:
                caption += f" · {gen_tps:.1f} t/s"
            self.status.set_caption(caption)
            self.status.grid()
        else:
            self.status.grid_remove()
            self.output_hint.place(relx=.5, rely=.5, anchor="center")
        for control in (self.copy_button, self.swap_button, self.rephrase_button):
            control.state(["!disabled"] if text else ["disabled"])
        self._draw_engine()

    def swap(self):
        if not self.result or self.active is not None:
            return
        text = self.result["translatedText"]
        previous = self.result["direction"]
        self.set_direction("to_dragon" if previous == "to_plain" else "to_plain")
        self.set_source(text)
        self.editor.focus_set()
        self.toast("已互换方向")
        self.translate()

    def copy_translation(self):
        if self.result:
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(self.result["translatedText"])
            except tk.TclError:
                self.toast("剪贴板正忙，请再试一次", gentle=True)
            else:
                self.toast("已复制")

    def toast(self, message, gentle=False):
        self.notice.set(message)
        self.notice_ink = "rose" if gentle else "accent"
        self.notice_label.configure(foreground=self.theme.colors[self.notice_ink])
        started = time.monotonic()
        def fade():
            progress = min(1, max(0, (time.monotonic() - started - 2.5) / .5))
            p = self.theme.colors
            ink, bg = (bytes.fromhex(p[k][1:]) for k in (self.notice_ink, "paper"))
            color = bytes(round(a + (b-a)*progress) for a, b in zip(ink, bg))
            self.notice_label.configure(foreground="#" + color.hex())
            if progress < 1:
                self._later("toast", 40, fade)
            else:
                self.notice.set("")
        self._later("toast", 2500, fade)

    def _spawn(self, target, *args):
        worker = threading.Thread(target=target, args=args)
        self.workers.append(worker)
        worker.start()
        return worker

    def _poll(self):
        self.workers = [worker for worker in self.workers if worker.is_alive()]
        while True:
            try:
                kind, token, data = self.mailbox.get_nowait()
            except Empty:
                break
            if kind == "probe":
                self.probing.discard(token)
                self.environments[token] = data
                self._draw_engine()
                if self.dialog is not None:
                    self.dialog.update_environment(token)
                if (token == "local_model" and not self.closing and not self._missing_model_prompted
                        and data.get("runtimePath") and not data.get("models") and self.download_cancel is None):
                    self._missing_model_prompted = True
                    self.toast("未检测到本地模型，可直接 8 线程自动下载", gentle=True)
                    self.open_settings()
            elif kind == "download_progress":
                if token is self.download_cancel:
                    self.download_info = data
                    self._draw_engine()
                    if self.dialog is not None:
                        self.dialog.update_download_progress()
            elif kind == "download_done":
                if token is self.download_cancel:
                    self.download_cancel = None
                    self.download_info = None
                    self.download_error = ""
                    model_name = Path(data).name
                    self._save({"local_model_path": model_name})
                    self._ensure_probe("local_model", force=True)
                    self.toast(f"模型 {model_name} 已下载完成，可以开始翻译")
                    if self.dialog is not None:
                        self.dialog.local_name.set(model_name)
                        self.dialog.update_download_state()
            elif kind == "runtime_download_done":
                if token is self.download_cancel:
                    self.download_cancel = None
                    self.download_info = None
                    self.download_error = ""
                    backend_id, _exe = data
                    label_name = "CUDA" if backend_id == "cuda" else "ROCm"
                    self._invalidate(release_model=True)
                    self._ensure_probe("local_model", force=True)
                    self.toast(f"{label_name} 加速运行时已安装，正在重新检测计算设备")
                    if self.dialog is not None:
                        self.dialog.update_download_state()
            elif kind == "download_cancelled":
                if token is self.download_cancel:
                    self.download_cancel = None
                    self.download_info = None
                    self.download_error = ""
                    self._draw_engine()
                    self.toast(data, gentle=True)
                    if self.dialog is not None:
                        self.dialog.update_download_state()
            elif kind == "download_error":
                if token is self.download_cancel:
                    self.download_cancel = None
                    self.download_info = None
                    self.download_error = data
                    self._draw_engine()
                    self.toast(data, gentle=True)
                    if self.dialog is not None:
                        self.dialog.update_download_state()
            elif kind == "stream":
                if token is self.active and not token.is_set():
                    self._show_streaming(data)
            else:
                self._edited()
                if token is self.active and not token.is_set():
                    self._idle()
                    if kind == "result":
                        self._show_result(data)
                    else:
                        if not self.result:
                            self._show_result(None)
                        self.toast(data, gentle=True)
        now = time.monotonic()
        if not self.closing and self.active is None and now - self._last_idle_check >= 5.0:
            self._last_idle_check = now
            idle_min = int(self.settings.get("idle_unload_minutes", 15) or 0)
            if idle_min > 0:
                runtime = get_local_model_runtime()
                last_act = getattr(runtime, "last_activity", 0.0)
                if getattr(runtime, "is_loaded", False) is True and isinstance(last_act, (int, float)) and last_act > 0:
                    if now - last_act >= idle_min * 60:
                        self._release_model()
                        self.toast(f"空闲超过 {idle_min} 分钟，已自动释放显存", gentle=True)
        self._later("mail", 35, self._poll)

    def _release_model(self):
        if self.stopping is None or not self.stopping.is_alive():
            self.stopping = self._spawn(_stop_model)

    def _shutdown(self):
        if self.closing:
            return
        self.closing = True
        if self.active is not None:
            self.active.set()
        if self.download_cancel is not None:
            self.download_cancel.set()
        self._release_model()
        for key in list(self.timers):
            self._unschedule(key)
        # 设置在操作时逐项合并保存，退出时不以旧快照覆盖其他窗口刚保存的选项。
        with suppress(OSError):
            storage.save_settings({}, self.data_dir, desktop=True)

    def close(self):
        if self.closing:
            return
        self._shutdown()
        self.root.withdraw()
        if self.dialog is not None:
            self.dialog.close()
        def finish():
            if any(worker.is_alive() for worker in self.workers):
                self._later("close", 25, finish)
            else:
                self.root.destroy()
        finish()

    def _destroyed(self, event):
        if event.widget is self.root:
            self._shutdown()


def launch_gui():
    enable_high_dpi()
    root = tk.Tk()
    app = Workbench(root)
    try:
        root.mainloop()
    finally:
        app._shutdown()
        for worker in app.workers:
            worker.join()
