"""随主题切换的本地模型设置窗口，仅保留内置离线小模型配置与 GitHub 多线程自动下载。"""

from contextlib import suppress
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .gui_theme import asset_path, button, frame, label
from .local_model import format_device_option, get_local_model_runtime
from .model_downloader import MIRROR_OPTIONS, MODEL_PRESETS


ENGINES = {"local_model": "内置小模型 (CUDA / ROCm / Vulkan / CPU)"}
MODEL_HINT = "将 GGUF 模型放入程序同目录 models/，llama-server.exe 放入 runtime/ 即可离线运行"
ACCEL_HINT = "优先 CUDA / ROCm，检测不到或失败自动退回 Vulkan → CPU"
DOWNLOAD_TITLE = "从 GitHub 自动下载龙语模型（8 线程断点续传）"
AUTO_DEVICE_LABEL = "自动优选（CUDA / ROCm → Vulkan → CPU）"
CPU_DEVICE_LABEL = "纯 CPU（不使用显卡）"


def _format_download_progress(info):
    if not info:
        return "正在准备 8 线程下载…"
    stage = info.get("stage") or "正在下载…"
    total = int(info.get("totalBytes") or 0)
    done = int(info.get("downloadedBytes") or 0)
    if total <= 0:
        return stage
    pct = int(info.get("percent") or 0)
    done_mb = done / (1024 * 1024)
    total_mb = total / (1024 * 1024)
    parts = [f"{stage} · {pct}% · {done_mb:.0f}/{total_mb:.0f} MB"]
    speed = int(info.get("speedBytesPerSec") or 0)
    threads = int(info.get("activeThreads") or 0)
    if speed > 0:
        parts.append(f"{speed / (1024 * 1024):.1f} MB/s")
    if threads > 0:
        parts.append(f"{threads} 线程")
    return " · ".join(parts)


class EngineDialog:
    def __init__(self, app):
        self.app = app
        self.px = px = app.theme.px
        self.window = w = tk.Toplevel(app.root)
        w.withdraw()
        w.title("本地模型设置")
        w.transient(app.root)
        w.resizable(False, False)
        with suppress(tk.TclError):
            w.iconbitmap(str(asset_path("app_icon.ico")))
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", self.close)
        w.bind("<Map>", lambda e: app.theme.titlebar(w) if e.widget is w else None)
        self.mode = tk.StringVar(w, "local_model")
        self.local_name = tk.StringVar(w, Path(app.settings["local_model_path"]).name)
        self.compute_device_label = tk.StringVar(w, AUTO_DEVICE_LABEL)
        self._device_label_to_key = {AUTO_DEVICE_LABEL: "auto", CPU_DEVICE_LABEL: "cpu"}
        self.idle_auto_unload = tk.BooleanVar(w, int(app.settings.get("idle_unload_minutes", 15) or 0) > 0)
        self.preset_name = tk.StringVar(w, app.download_preset_label)
        self.mirror_name = tk.StringVar(w, app.download_mirror_label)
        self.download_status = tk.StringVar(w)
        self.error = tk.StringVar(w)
        self.width = min(px(590), round(w.winfo_screenwidth() * .94))

        body = frame(w, "Paper", padding=px(18))
        body.pack(fill="both", expand=True)
        border = frame(body, "Border", padding=1)
        border.pack(fill="x")
        sheet = frame(border, padding=(px(17), px(13)))
        sheet.pack(fill="both", expand=True)
        head = frame(sheet)
        head.pack(fill="x")
        label(head, ENGINES["local_model"], "Heading").pack(side="left")
        frame(sheet, "Border", height=1).pack(fill="x", pady=(px(10), px(9)))
        self.details = frame(sheet)
        self.details.pack(fill="x")
        self.download_box = frame(sheet)
        self.download_bar = None
        self.download_button = None
        self.preset_box = None
        self.mirror_box = None
        self.error_label = label(body, textvariable=self.error, kind="Rose", surface="Paper", anchor="w")
        footer = frame(body, "Paper")
        footer.pack(side="bottom", fill="x", pady=(px(13), 0))
        label(footer, ACCEL_HINT, "Small", "Paper", anchor="w").pack(side="left")
        self.save_button = button(footer, "保存", self.save, "Action")
        self.save_button.pack(side="right")
        self.apply_theme()
        self.app._ensure_probe("local_model")
        self._render()
        w.deiconify()
        w.grab_set()
        self.save_button.focus_set()

    def apply_theme(self):
        theme = self.app.theme
        self.window.configure(bg=theme.colors["paper"])
        theme.titlebar(self.window)

    def _size(self):
        w, parent = self.window, self.app.root
        w.update_idletasks()
        width, height = self.width, w.winfo_reqheight()
        x = parent.winfo_rootx() + (parent.winfo_width() - width)//2
        y = parent.winfo_rooty() + (parent.winfo_height() - height)//2
        x = max(0, min(w.winfo_screenwidth()-width, x))
        y = max(0, min(w.winfo_screenheight()-height-self.px(38), y))
        w.geometry(f"{width}x{height}+{x}+{y}")

    @staticmethod
    def _has_partial_cache(env):
        models_dir = (env or {}).get("modelsDir")
        if not models_dir:
            return False
        cache_dir = Path(models_dir) / ".download_cache"
        try:
            return cache_dir.is_dir() and any(cache_dir.iterdir())
        except OSError:
            return False

    def _render(self):
        for child in self.details.winfo_children():
            child.destroy()
        px = self.px
        panel = self.details
        panel.columnconfigure(1, weight=1)
        env = self.app.environments.get("local_model")
        if env is None:
            status = "正在检测本机环境……"
        else:
            runtime = "已找到 llama-server.exe" if env.get("runtimePath") else "未找到 llama-server.exe"
            accel = f" · {env['accelerationLabel']}" if env.get("accelerationLabel") else ""
            status = f"{runtime} · {len(env['models'])} 个 GGUF 模型{accel}"
        self.probe_status = label(panel, status, "Small", wraplength=self.width-px(150), justify="left")
        self.probe_status.grid(row=0, column=0, columnspan=2, sticky="w")
        self.rescan = button(panel, "重新检测", self._rescan)
        self.rescan.grid(row=0, column=2, sticky="e")
        if env is None:
            self.rescan.state(["disabled"])
            self._render_download_box(None)
            self._size()
            return
        if self.app.download_cancel is not None:
            self.rescan.state(["disabled"])
        names = [model["name"] for model in env["models"]]
        if self.local_name.get() not in names:
            self.local_name.set(env.get("defaultModelName") or "")
        next_row = 1
        if len(names) > 1:
            self.model_box = self._combo(next_row, "模型", self.local_name, names)
            next_row += 1
        elif names:
            label(panel, "模型").grid(row=next_row, column=0, sticky="w", pady=px(5))
            label(panel, names[0], anchor="w", wraplength=self.width-px(128)).grid(
                row=next_row, column=1, columnspan=2, sticky="w", padx=(px(12), 0))
            next_row += 1

        # 计算设备选择器（自动优选 CUDA/ROCm→Vulkan→CPU / 手动指定具体显卡与后端 / 纯 CPU）
        selected_model_size = next(
            (int(m.get("sizeBytes") or 0) for m in env.get("models", []) if m.get("name") == self.local_name.get()),
            0,
        )
        device_options = [(AUTO_DEVICE_LABEL, "auto")]
        seen_labels = {AUTO_DEVICE_LABEL}
        for dev in env.get("gpuDevices") or ():
            if dev.get("isSoftware"):
                continue
            key = dev.get("deviceKey") or dev.get("id") or ""
            if not key:
                continue
            text = format_device_option(dev, selected_model_size)
            if text in seen_labels:
                text = f"{text} [{dev.get('id', '')}]"
            seen_labels.add(text)
            device_options.append((text, key))
        device_options.append((CPU_DEVICE_LABEL, "cpu"))
        self._device_label_to_key = dict(device_options)
        saved_dev = str(self.app.settings.get("compute_device", "auto") or "auto").strip()
        chosen_label = next(
            (lbl for lbl, key in device_options if key.lower() == saved_dev.lower()),
            AUTO_DEVICE_LABEL,
        )
        self.compute_device_label.set(chosen_label)
        self.device_box = self._combo(next_row, "计算设备", self.compute_device_label, [lbl for lbl, _ in device_options])
        next_row += 1

        # 若检测到本机已有 NVIDIA CUDA 或 AMD ROCm 驱动但尚未安装对应加速运行时，提供一键安装入口
        drivers = env.get("systemDrivers") or {}
        installed_backends = set(env.get("installedBackends") or ())
        missing_native = []
        if drivers.get("cudaDriver") and "cuda" not in installed_backends:
            missing_native.append(("cuda", "CUDA"))
        if drivers.get("rocmDriver") and "rocm" not in installed_backends:
            missing_native.append(("rocm", "ROCm"))
        if missing_native and env.get("runtimePath"):
            accel_row = frame(panel)
            accel_row.grid(row=next_row, column=0, columnspan=3, sticky="ew", pady=(px(4), 0))
            accel_row.columnconfigure(0, weight=1)
            names_text = " / ".join(lbl for _, lbl in missing_native)
            label(accel_row, f"检测到本机 {names_text} 驱动，安装专用运行时可进一步提速（异常自动退回 Vulkan）",
                  "Small", wraplength=self.width-px(210), justify="left").grid(row=0, column=0, sticky="w")
            btn_col = 1
            for backend_id, backend_lbl in missing_native:
                btn = button(accel_row, f"安装 {backend_lbl} 加速",
                             lambda b=backend_id: self._install_backend_runtime(b), "Copy")
                btn.grid(row=0, column=btn_col, sticky="e", padx=(px(6), 0))
                if self.app.download_cancel is not None:
                    btn.state(["disabled"])
                btn_col += 1
            next_row += 1

        if not env["available"]:
            label(panel, MODEL_HINT, "Small", wraplength=self.width-px(85), justify="left").grid(
                row=next_row, column=0, columnspan=3, sticky="w", pady=(px(7), 0))
        else:
            vram_row = frame(panel)
            vram_row.grid(row=next_row, column=0, columnspan=3, sticky="ew", pady=(px(6), 0))
            vram_row.columnconfigure(0, weight=1)
            ttk.Checkbutton(vram_row, text="空闲 15 分钟自动卸载模型释放显存",
                            variable=self.idle_auto_unload).grid(row=0, column=0, sticky="w")
            self.unload_button = button(vram_row, "立即释放显存", self.app.release_vram_now)
            self.unload_button.grid(row=0, column=1, sticky="e")
            if getattr(get_local_model_runtime(), "is_loaded", False) is not True:
                self.unload_button.state(["disabled"])
        self._render_download_box(env)
        self._size()

    def _install_backend_runtime(self, backend):
        self.app.start_runtime_download(backend, self.mirror_name.get())

    def _current_preset(self):
        return next((p for p in MODEL_PRESETS if p["label"] == self.preset_name.get()), MODEL_PRESETS[0])

    def _download_button_label(self, env):
        preset = self._current_preset()
        if self._has_partial_cache(env):
            return f"继续下载 {preset['short']}"
        return f"8 线程下载 {preset['short']} 模型"

    def _on_preset_changed(self, _event=None):
        if self.download_button is not None and self.app.download_cancel is None:
            env = self.app.environments.get("local_model")
            self.download_button.configure(text=self._download_button_label(env))

    def _render_download_box(self, env):
        for child in self.download_box.winfo_children():
            child.destroy()
        self.download_bar = None
        self.download_button = None
        self.preset_box = None
        self.mirror_box = None
        downloading = self.app.download_cancel is not None
        installed_names = {m["name"] for m in (env or {}).get("models", [])}
        all_installed = all(p["modelName"] in installed_names for p in MODEL_PRESETS)
        need_download = env is not None and (not all_installed or downloading or bool(self.app.download_error))
        if not need_download:
            self.download_box.pack_forget()
            return

        px = self.px
        box = self.download_box
        box.pack(fill="x", pady=(px(10), 0))
        box.columnconfigure(1, weight=1)
        frame(box, "Border", height=1).grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, px(9)))
        label(box, DOWNLOAD_TITLE, "Small", wraplength=self.width-px(85), justify="left").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, px(6)))

        label(box, "版本").grid(row=2, column=0, sticky="w", padx=(0, px(10)))
        preset_labels = [item["label"] for item in MODEL_PRESETS]
        if self.preset_name.get() not in preset_labels:
            self.preset_name.set(preset_labels[0])
        self.preset_box = ttk.Combobox(box, textvariable=self.preset_name, values=preset_labels,
                                       state="disabled" if downloading else "readonly", width=28)
        self.preset_box.grid(row=2, column=1, columnspan=2, sticky="ew", pady=px(2))
        self.preset_box.bind("<<ComboboxSelected>>", self._on_preset_changed)

        label(box, "线路").grid(row=3, column=0, sticky="w", padx=(0, px(10)))
        mirror_labels = [item[0] for item in MIRROR_OPTIONS]
        if self.mirror_name.get() not in mirror_labels:
            self.mirror_name.set(mirror_labels[0])
        self.mirror_box = ttk.Combobox(box, textvariable=self.mirror_name, values=mirror_labels,
                                       state="disabled" if downloading else "readonly", width=22)
        self.mirror_box.grid(row=3, column=1, sticky="ew", pady=px(2))

        if downloading:
            self.download_button = button(box, "暂停下载", self._toggle_download, "Cancel")
        else:
            self.download_button = button(box, self._download_button_label(env), self._toggle_download, "Copy")
        self.download_button.grid(row=3, column=2, sticky="e", padx=(px(8), 0))

        if downloading:
            self.download_bar = ttk.Progressbar(box, orient="horizontal", mode="determinate", maximum=100)
            self.download_bar.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(px(8), px(4)))
            self.download_status.set(_format_download_progress(self.app.download_info))
            self.download_bar["value"] = int((self.app.download_info or {}).get("percent") or 0)
            label(box, textvariable=self.download_status, kind="Small",
                  wraplength=self.width-px(85), justify="left").grid(row=5, column=0, columnspan=3, sticky="w")
        elif self.app.download_error:
            label(box, self.app.download_error, "Rose",
                  wraplength=self.width-px(85), justify="left").grid(
                row=4, column=0, columnspan=3, sticky="w", pady=(px(6), 0))

    def _toggle_download(self):
        if self.app.download_cancel is not None:
            self.app.cancel_model_download()
        else:
            self.app.start_model_download(self.mirror_name.get(), self.preset_name.get())

    def update_download_state(self):
        self._render()

    def update_download_progress(self):
        if self.download_bar is None:
            self._render()
            return
        info = self.app.download_info or {}
        self.download_bar["value"] = int(info.get("percent") or 0)
        self.download_status.set(_format_download_progress(info))

    def _rescan(self):
        self.app._ensure_probe("local_model", force=True)
        self._render()

    def update_environment(self, mode):
        if mode == "local_model":
            self._render()

    def _combo(self, row, title, variable, values):
        panel, px = self.details, self.px
        label(panel, title).grid(row=row, column=0, sticky="w", padx=(0, px(12)))
        combo = ttk.Combobox(panel, textvariable=variable, values=values, state="readonly", width=18)
        combo.grid(row=row, column=1, columnspan=2, sticky="ew", pady=px(3))
        return combo

    def _invalid(self, message):
        self.error.set(message)
        self.error_label.pack(fill="x", pady=(self.px(6), 0))
        self._size()

    def save(self):
        changes = {
            "mode": "local_model",
            "fallback_to_local": False,
            "idle_unload_minutes": 15 if self.idle_auto_unload.get() else 0,
            "compute_device": self._device_label_to_key.get(self.compute_device_label.get(), "auto"),
        }
        if "local_model" in self.app.environments:
            # 仅保存文件名，模型目录随可执行文件移动后仍可使用。
            changes["local_model_path"] = self.local_name.get()
        if self.app.apply_settings(changes):
            self.close()
        else:
            self._invalid("无法保存设置，请检查数据目录的权限。")

    def close(self, event=None):
        self.app.dialog = None
        self.window.destroy()
        if not self.app.closing:
            self.app.editor.focus_set()
        return "break"
