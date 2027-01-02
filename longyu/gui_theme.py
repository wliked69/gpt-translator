"""白龙设定稿配色、窗口装饰和可用键盘操作的切角铭牌。"""

import ctypes
from ctypes import wintypes
from math import gcd
from pathlib import Path
import sys
import tkinter as tk
from tkinter import font, ttk


PALETTES = {
    "day": dict(paper="#FCFBFD", card="#FFFFFF", soft="#F3EFFA", tint="#EAE3F6",
                line="#D7CEE9", edge="#B8AAD6", accent="#6E5D94", hover="#5A497E", on_accent="#FFFFFF",
                ink="#342B47", muted="#7D7294", hint="#978CA8", blush="#FBEAE7", rose="#9A5364"),
    "night": dict(paper="#15121F", card="#1E1A2C", soft="#29233B", tint="#362E49",
                  line="#3E3556", edge="#6F6089", accent="#B5A1E5", hover="#C8B7F0", on_accent="#171222",
                  ink="#F1ECF9", muted="#A499BD", hint="#9389A8", blush="#3B2632", rose="#E3A2B0"),
}


def enable_high_dpi():
    if sys.platform == "win32":
        try:
            if ctypes.windll.shcore.SetProcessDpiAwareness(2) in (0, -2147024891):
                return
        except (AttributeError, OSError):
            pass
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def apply_win_titlebar_theme(window, is_dark, caption_rgb):
    if sys.platform != "win32":
        return
    try:
        ancestor = ctypes.windll.user32.GetAncestor
        ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        ancestor.restype = wintypes.HWND
        hwnd = ancestor(window.winfo_id(), 2)
        attr = ctypes.windll.dwmapi.DwmSetWindowAttribute
        attr.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
        red, green, blue = bytes.fromhex(caption_rgb.lstrip("#"))
        for key, value in ((20, int(is_dark)), (35, red | green << 8 | blue << 16)):
            data = wintypes.DWORD(value)
            attr(hwnd, key, ctypes.byref(data), ctypes.sizeof(data))
    except (AttributeError, OSError, ctypes.ArgumentError, tk.TclError):
        pass


def asset_path(name):
    directory = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return directory / "assets" / name


def badge_image(root, scale):
    image = tk.PhotoImage(master=root, file=str(asset_path("app_badge.png")))
    target = max(24, min(144, 8 * round(44 * scale / 8)))
    divisor = gcd(image.width(), target)
    return image.zoom(target // divisor).subsample(image.width() // divisor)


class DeskTheme:
    def __init__(self, root):
        self.root = root
        self.scale = root.winfo_fpixels("1i") / 96
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        families = set(font.families(root))
        fallback = font.nametofont("TkDefaultFont", root=root).actual("family")
        self.family = next((f for f in ("Microsoft YaHei UI", "Microsoft YaHei", "微软雅黑", "PingFang SC",
                                        "Noto Sans CJK SC") if f in families), fallback)
        self.serif = next((f for f in ("华文中宋", "STZhongsong", "Noto Serif CJK SC", "宋体", "SimSun")
                           if f in families), self.family)
        self.small_font = font.Font(root=root, family=self.family, size=9)
        self.control_font = font.Font(root=root, family=self.family, size=10)

    def px(self, value):
        return round(value * self.scale)

    def apply(self, name):
        self.name = name
        self.colors = p = PALETTES[name]
        s = self.style
        self.root.configure(bg=p["paper"])
        s.configure(".", font=(self.family, 10), background=p["card"], foreground=p["ink"],
                    bordercolor=p["line"], lightcolor=p["line"], darkcolor=p["line"],
                    focuscolor=p["accent"], selectbackground=p["tint"], selectforeground=p["ink"])
        for surface in ("Paper", "Card"):
            bg = p[surface.lower()]
            s.configure(surface + ".TFrame", background=bg)
            for kind, face, size, color in (("Body", self.family, 10, "ink"), ("Small", self.family, 9, "muted"),
                                            ("Hint", self.family, 10, "hint"), ("Rose", self.family, 9, "rose"),
                                            ("Title", self.serif, 21, "accent"), ("Heading", self.serif, 15, "ink")):
                s.configure(f"{kind}.{surface}.TLabel", background=bg, foreground=p[color], font=(face, size))
        s.configure("Border.TFrame", background=p["line"])
        s.configure("TPanedwindow", background=p["paper"])
        s.configure("Sash", sashthickness=self.px(14), gripcount=0)
        for kind, bg, ink, hover, pad in (
                ("Action", "accent", "on_accent", "hover", (22, 7)),
                ("Quiet", "card", "muted", "soft", (7, 3)),
                ("Copy", "soft", "accent", "tint", (12, 3)),
                ("Nav", "paper", "accent", "soft", (10, 6)),
                ("Cancel", "blush", "rose", "blush", (12, 6))):
            key = kind + ".TButton"
            s.configure(key, background=p[bg], foreground=p[ink], padding=tuple(self.px(v) for v in pad),
                        relief="flat", borderwidth=0, width=0, anchor="center", focusthickness=1,
                        focuscolor=p["on_accent" if kind == "Action" else "edge"])
            s.map(key, background=[("disabled", p["soft"] if kind == "Action" else p[bg]),
                                   ("pressed", p[hover]), ("active", p[hover])],
                  foreground=[("disabled", p["hint"])], relief=[("pressed", "flat")])
        for key in ("TCheckbutton", "TRadiobutton"):
            s.configure(key, background=p["card"], foreground=p["ink"], indicatorbackground=p["card"],
                        indicatorforeground=p["on_accent"], indicatorsize=self.px(13),
                        indicatormargin=(0, 0, self.px(6), 0), upperbordercolor=p["edge"], lowerbordercolor=p["edge"],
                        padding=(self.px(3), self.px(4)))
            s.map(key, background=[("active", p["soft"])],
                  indicatorbackground=[("selected", p["accent"])])
        s.configure("TEntry", fieldbackground=p["card"], insertcolor=p["ink"], padding=self.px(5))
        s.configure("TCombobox", fieldbackground=p["card"], arrowcolor=p["accent"], padding=self.px(5))
        s.map("TCombobox", fieldbackground=[("readonly", p["card"])], foreground=[("readonly", p["ink"])],
              selectbackground=[("readonly", p["card"])], selectforeground=[("readonly", p["ink"])])
        self.root.option_add("*TCombobox*Listbox.background", p["card"])
        self.root.option_add("*TCombobox*Listbox.foreground", p["ink"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", p["tint"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", p["ink"])
        s.configure("Vertical.TScrollbar", background=p["line"], troughcolor=p["card"], borderwidth=0,
                    arrowcolor=p["muted"], arrowsize=self.px(10))
        s.configure("Horizontal.TProgressbar", background=p["accent"], troughcolor=p["soft"],
                    bordercolor=p["line"], lightcolor=p["accent"], darkcolor=p["accent"],
                    thickness=self.px(7))

    def titlebar(self, window):
        apply_win_titlebar_theme(window, self.name == "night", self.colors["paper"])

    def text_colors(self, widget):
        p = self.colors
        widget.configure(bg=p["card"], fg=p["ink"], insertbackground=p["accent"],
                         selectbackground=p["tint"], selectforeground=p["ink"], inactiveselectbackground=p["soft"])


def frame(parent, surface="Card", **kwargs):
    return ttk.Frame(parent, style=surface + ".TFrame", **kwargs)


def label(parent, text="", kind="Body", surface="Card", **kwargs):
    return ttk.Label(parent, text=text, style=f"{kind}.{surface}.TLabel", **kwargs)


def button(parent, text, command, kind="Quiet"):
    return ttk.Button(parent, text=text, command=command, style=kind + ".TButton", cursor="hand2", takefocus=True)


def _diamond(canvas, x, y, radius, fill, outline):
    canvas.create_polygon(x-radius, y, x, y-radius, x+radius, y, x, y+radius, fill=fill, outline=outline)


class Ornament(tk.Canvas):
    def __init__(self, parent, theme, position, width=20):
        super().__init__(parent, width=theme.px(width), height=theme.px(12), bd=0, highlightthickness=0)
        self.theme, self.position = theme, position
        self.bind("<Configure>", self.draw)

    def draw(self, event=None):
        p, px = self.theme.colors, self.theme.px
        w, y = self.winfo_width(), self.winfo_height() // 2
        self.configure(bg=p["paper"])
        self.delete("all")
        center = {"left": w-px(4), "right": px(4), "middle": w//2}[self.position]
        gap = px(8)
        if center > gap:
            self.create_line(0, y, center-gap, y, fill=p["line"])
        if center + gap < w:
            self.create_line(center+gap, y, w, y, fill=p["line"])
        _diamond(self, center, y, px(2.5), p["paper"] if self.position == "middle" else p["edge"], p["edge"])


class Plaque(tk.Canvas):
    """方向和浓度为切角铭牌，引擎和译文状态为圆弧胶囊。"""

    def __init__(self, parent, theme, kind, caption="", command=None):
        super().__init__(parent, height=theme.px(26 if kind == "status" else 33), width=1,
                         bd=0, highlightthickness=0, takefocus=bool(command), cursor="hand2" if command else "")
        self.theme, self.kind, self.command = theme, kind, command
        self.face = theme.small_font if kind in ("status", "intensity") else theme.control_font
        self.selected = self.ready = self.hovered = False
        self.caption = ""
        self.set_caption(caption)
        self.bind("<Configure>", self.draw)
        if command:
            self.bind("<Enter>", lambda e: self._hover(True))
            self.bind("<Leave>", lambda e: self._hover(False))
            self.bind("<FocusIn>", self.draw)
            self.bind("<FocusOut>", self.draw)
            self.bind("<Button-1>", lambda e: self.focus_set())
            self.bind("<ButtonRelease-1>", self._released)
            for key in ("<Return>", "<space>"):
                self.bind(key, self.invoke)

    def invoke(self, event=None):
        if self.command:
            self.command()
        return "break"

    def _released(self, event):
        if 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.invoke()

    def _hover(self, hovered):
        self.hovered = hovered
        self.draw()

    def set_caption(self, caption):
        self.caption = caption
        extra = {"direction": 30, "intensity": 20, "engine": 40, "status": 16}[self.kind]
        width = self.face.measure(caption) + self.theme.px(extra)
        if self.kind == "engine":
            width = min(width, self.theme.px(250))
        elif self.kind == "status":
            width = min(width, self.theme.px(260))
        self.configure(width=width)
        self.draw()

    def draw(self, event=None):
        p, px = self.theme.colors, self.theme.px
        surface = p["card" if self.kind == "status" else "paper"]
        self.configure(bg=surface)
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 5 or h < 5:
            return
        focus = self.command and self.tk.call("focus") == str(self)
        mid = h / 2
        if self.kind in ("direction", "intensity"):
            cut = px(7 if self.kind == "intensity" else 9)
            fill = p["tint"] if self.selected else p["soft"] if self.hovered else surface
            edge = p["accent"] if self.selected or focus else p["edge"] if self.hovered else p["line"]
            self.create_polygon(1, mid, cut, 1, w-cut, 1, w-1, mid, w-cut, h-2, cut, h-2,
                                fill=fill, outline=edge, width=2 if focus else 1)
            self.create_text(w/2, mid, text=self.caption, font=self.face, fill=p["accent" if self.selected else "ink"])
            return
        fill = p["tint"] if self.hovered else p["soft"]
        radius = min(mid-1, (w-2)/2)
        # 两个半圆与水平线共用精确端点，边框始终为一个物理像素。
        for left, start in ((1, 90), (w-1-2*radius, -90)):
            self.create_arc(left, 1, left+2*radius, h-2, start=start, extent=180, fill=fill, outline=fill)
        self.create_rectangle(1+radius, 1, w-1-radius, h-2, fill=fill, outline=fill)
        if focus or self.kind == "engine":
            edge = p["accent"] if focus else p["line"]
            for left, start in ((1, 90), (w-1-2*radius, -90)):
                self.create_arc(left, 1, left+2*radius, h-2, start=start, extent=180, style="arc", outline=edge)
            for y in (1, h-2):
                self.create_line(1+radius, y, w-1-radius, y, fill=edge)
        start = px(9)
        if self.kind == "engine":
            x, r = px(14), px(3)
            self.create_oval(x-r, mid-r, x+r, mid+r, outline=p["accent" if self.ready else "muted"],
                             fill=p["accent"] if self.ready else fill)
            start = px(25)
        caption = self.caption
        limit = w - start - px(8)
        if self.kind == "status" and self.face.measure(caption) > limit:
            caption = caption.removeprefix("已识别：")
            parts = caption.split(" · ")
            compact = caption.replace(" → ", "→").replace(" · ", "·")
            for variant in (caption, compact, parts[0] + " · " + parts[-1], parts[-1]):
                caption = variant
                if self.face.measure(variant) <= limit:
                    break
        if self.face.measure(caption) > limit:
            while caption and self.face.measure(caption + "…") > limit:
                caption = caption[:-1]
            caption += "…"
        self.create_text(start, mid, text=caption, font=self.face, anchor="w", fill=p["accent"])
