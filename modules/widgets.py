# -*- coding: utf-8 -*-
"""Theme und Widgets: Ebenholz, Elfenbein, Messing."""
import sys
import ctypes
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

BG = "#131110"
PANEL = "#1c1917"
PANEL2 = "#272220"
PANEL_H = "#332c28"
BORDER = "#38302a"
FG = "#f3ecdf"
MUTED = "#a2968a"
ACCENT = "#cfa964"
ACCENT_H = "#e4c58a"
DANGER = "#c8675c"
WARN = "#e09a4f"
BLUE = "#8fb0c4"
INK = "#1a1408"
FONT = "Segoe UI"
SERIF = "Palatino Linotype"
MONO = "Consolas"
S = 1.0  # DPI-Faktor, wird in apply_dark_theme gesetzt


def px(v):
    return int(round(v * S))


_cache = {}


def rounded(w, h, r, fill, outline=None):
    """Kantengeglättetes, abgerundetes Rechteck (4-fach Supersampling)."""
    key = (w, h, r, fill, outline)
    if key not in _cache:
        img = Image.new("RGBA", (w * 4, h * 4), (0, 0, 0, 0))
        ImageDraw.Draw(img).rounded_rectangle(
            (0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=fill, outline=outline, width=4 if outline else 0)
        _cache[key] = ImageTk.PhotoImage(img.resize((w, h), Image.LANCZOS))
    return _cache[key]


def make_app_icon(size=256):
    s = size * 4
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, s - 1, s - 1], int(s * .22), fill=PANEL2, outline=ACCENT, width=max(2, s // 40))

    def box(a, b, c, e):
        return [a * s, b * s, c * s, e * s]

    d.ellipse(box(.37, .17, .63, .43), fill=ACCENT)
    d.polygon([(.43 * s, .40 * s), (.57 * s, .40 * s), (.69 * s, .70 * s), (.31 * s, .70 * s)], fill=ACCENT)
    d.rounded_rectangle(box(.24, .69, .76, .81), int(s * .04), fill=ACCENT_H)
    return img.resize((size, size), Image.LANCZOS)


def apply_dark_theme(root, icon_holder):
    global S
    S = max(1.0, root.winfo_fpixels("1i") / 96.0)
    root.configure(bg=BG)
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    for name in ("Dark.TCombobox", "Dark.TSpinbox"):
        st.configure(name, fieldbackground=PANEL2, background=PANEL2, foreground=FG, bordercolor=BORDER,
                     lightcolor=PANEL2, darkcolor=PANEL2, arrowcolor=ACCENT, padding=(px(10), px(5)),
                     insertcolor=FG)
        st.map(name, fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)],
               bordercolor=[("focus", ACCENT), ("active", ACCENT)], background=[("active", PANEL_H)])
    for opt, val in (("background", PANEL2), ("foreground", FG), ("selectBackground", ACCENT),
                     ("selectForeground", INK), ("font", (FONT, 10))):
        root.option_add("*TCombobox*Listbox." + opt, val)
    try:
        icon_holder["ref"] = ImageTk.PhotoImage(make_app_icon(64))
        root.iconphoto(True, icon_holder["ref"])
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            root.update()
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            val = ctypes.c_int(1)
            for attr in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), 4) == 0:
                    break
        except Exception:
            pass


class StatusVar:
    def __init__(self, text=""):
        self._t, self._cb = text, None

    def set(self, t):
        self._t = t
        if self._cb:
            self._cb(t)

    def get(self):
        return self._t


class FlatButton(tk.Canvas):
    KINDS = {  # Füllung, Hover, Schrift, Rand
        "default": (PANEL2, PANEL_H, FG, BORDER),
        "primary": (ACCENT, ACCENT_H, INK, None),
        "danger": (DANGER, "#d97c71", "#fff8f2", None),
        "ghost": (PANEL, PANEL2, FG, BORDER),
    }

    def __init__(self, master, text, command, kind="default", height=30, padx=14, minwidth=0, size=9):
        self._font = tkfont.Font(family=FONT, size=size + 1,
                                 weight="bold" if kind in ("primary", "danger") else "normal")
        self.text, self.command, self.kind = text, command, kind
        self._padx, self._minw, self._bh = px(padx), px(minwidth), px(height + 4)
        self._hover = self._focus = False
        super().__init__(master, height=self._bh, width=self._width(), bg=master.cget("bg"),
                         highlightthickness=0, bd=0, cursor="hand2", takefocus=1)
        self.bind("<Enter>", lambda e: self._state(hover=True))
        self.bind("<Leave>", lambda e: self._state(hover=False))
        self.bind("<FocusIn>", lambda e: self._state(focus=True))
        self.bind("<FocusOut>", lambda e: self._state(focus=False))
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<ButtonRelease-1>", self._click)
        self.bind("<space>", lambda e: self.command())
        self.bind("<Return>", lambda e: self.command())
        self._draw()

    def _width(self):
        return max(self._minw, self._font.measure(self.text) + 2 * self._padx)

    def _state(self, hover=None, focus=None):
        if hover is not None:
            self._hover = hover
        if focus is not None:
            self._focus = focus
        self._draw()

    def _click(self, e):
        if 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height() and self.command:
            self.command()

    def _draw(self):
        bg, hov, fg, bd = self.KINDS.get(self.kind, self.KINDS["default"])
        w = self.winfo_width() if self.winfo_width() > 1 else self._width()
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=rounded(
            w, self._bh, px(8), hov if self._hover else bg, FG if self._focus else bd))
        self.create_text(w / 2, self._bh / 2, text=self.text, fill=fg, font=self._font)

    def set(self, text=None, kind=None):
        if text is not None:
            self.text = text
            self.configure(width=self._width())
        if kind is not None:
            self.kind = kind
        self._draw()


class ToggleRow(tk.Frame):
    def __init__(self, master, text, var, command=None):
        bg = master.cget("bg")
        super().__init__(master, bg=bg, cursor="hand2")
        self.var, self.command = var, command
        self.lbl = tk.Label(self, text=text, bg=bg, fg=FG, font=(FONT, 10), anchor="w")
        self.lbl.pack(side="left")
        self.sw = tk.Canvas(self, width=px(40), height=px(22), bg=bg, highlightthickness=0, bd=0, takefocus=1)
        self.sw.pack(side="right", padx=(px(14), 0))
        for w in (self, self.sw, self.lbl):
            w.bind("<Button-1>", self._click)
        self.sw.bind("<space>", self._click)
        self.sw.bind("<FocusIn>", lambda e: self.lbl.configure(fg=ACCENT_H))
        self.sw.bind("<FocusOut>", lambda e: self.lbl.configure(fg=FG))
        var.trace_add("write", lambda *a: self._draw())
        self._draw()

    def _click(self, e=None):
        self.var.set(not self.var.get())
        if self.command:
            self.command()

    def _draw(self):
        on = bool(self.var.get())
        self.sw.delete("all")
        self.sw.create_image(0, 0, anchor="nw", image=rounded(px(40), px(22), px(11), ACCENT if on else PANEL_H))
        self.sw.create_image(px(21 if on else 3), px(3), anchor="nw",
                             image=rounded(px(16), px(16), px(8), INK if on else MUTED))


class Chip(tk.Frame):
    """Statuszeile: farbiger Punkt und Text."""

    def __init__(self, master):
        bg = master.cget("bg")
        super().__init__(master, bg=bg)
        self.dot = tk.Label(self, text="●", bg=bg, fg=MUTED, font=(FONT, 9))
        self.dot.pack(side="left")
        self.lbl = tk.Label(self, text="", bg=bg, fg=FG, font=(FONT, 10))
        self.lbl.pack(side="left", padx=px(6))

    def set(self, text, color):
        self.dot.configure(fg=color)
        self.lbl.configure(text=text)


class Tabs(tk.Frame):
    """Reiterleiste mit übereinanderliegenden Seiten."""

    def __init__(self, master, names):
        super().__init__(master, bg=PANEL)
        bar = tk.Frame(self, bg=PANEL)
        bar.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        body = tk.Frame(self, bg=PANEL)
        body.pack(fill="both", expand=True, padx=px(18), pady=px(14))
        body.columnconfigure(0, weight=1)
        self.pages, self._heads = {}, {}
        for name in names:
            head = tk.Frame(bar, bg=PANEL, cursor="hand2")
            head.pack(side="left", padx=(px(18), px(4)))
            lbl = tk.Label(head, text=name, bg=PANEL, font=(FONT, 10), takefocus=1)
            lbl.pack(pady=(px(10), px(7)))
            line = tk.Frame(head, height=px(2), bg=PANEL)
            line.pack(fill="x")
            for seq in ("<Button-1>", "<space>", "<Return>"):
                lbl.bind(seq, lambda e, n=name: self.show(n))
            page = tk.Frame(body, bg=PANEL)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[name], self._heads[name] = page, (lbl, line)
        self.show(names[0])

    def show(self, name):
        for n, (lbl, line) in self._heads.items():
            lbl.configure(fg=FG if n == name else MUTED)
            line.configure(bg=ACCENT if n == name else PANEL)
        self.pages[name].tkraise()
