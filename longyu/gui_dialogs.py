"""随主题切换的本地模型设置窗口，仅保留内置离线小模型配置。"""

from contextlib import suppress
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .gui_theme import asset_path, button, frame, label


ENGINES = {"local_model": "内置小模型 (GPU/CPU)"}
MODEL_HINT = "将 GGUF 模型放入程序同目录 models/，llama-server.exe 放入 runtime/ 即可离线运行"
ACCEL_HINT = "自动优先 GPU 加速，不可用或失败时自动回退 CPU"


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
        self.error = tk.StringVar(w)
        self.width = min(px(520), round(w.winfo_screenwidth() * .94))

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
            self._size()
            return
        names = [model["name"] for model in env["models"]]
        if self.local_name.get() not in names:
            self.local_name.set(env.get("defaultModelName") or "")
        if len(names) > 1:
            self.model_box = self._combo(1, "模型", self.local_name, names)
        elif names:
            label(panel, "模型").grid(row=1, column=0, sticky="w", pady=px(5))
            label(panel, names[0], anchor="w", wraplength=self.width-px(128)).grid(
                row=1, column=1, columnspan=2, sticky="w", padx=(px(12), 0))
        if not env["available"]:
            label(panel, MODEL_HINT, "Small", wraplength=self.width-px(85), justify="left").grid(
                row=2, column=0, columnspan=3, sticky="w", pady=(px(7), 0))
        self._size()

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
        changes = {"mode": "local_model", "fallback_to_local": False}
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
