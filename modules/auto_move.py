# -*- coding: utf-8 -*-
"""
Auto-Zug für den Chess AI Analyzer.

Spielt den berechneten besten Zug per Maus (Klick – Klick) auf dem Brett:
- Modus "Manuell":      Du drückst eine (frei wählbare, globale) Taste -> der Zug wird ausgeführt.
- Modus "Automatisch":  Der Zug wird sofort nach der Berechnung gespielt. Die Taste pausiert / setzt fort.

Einbau (einmalig):   python auto_move.py --install "Chess analyzer.py"
(oder von Hand vor  `if __name__ == "__main__":`  einfügen:  import auto_move; auto_move.install(globals()) )

Einstellungen werden in automove.json neben dem Programm gespeichert.
Hinweis: In echten Online-Partien (chess.com, Lichess ...) sind Engine-Hilfe und automatische Züge verboten.
"""
import os
import sys
import json
import time
import random
import shutil
import threading
import subprocess
import traceback

import chess

DEFAULTS = {
    "enabled": False,
    "mode": "manual",
    "key": "F8",
    "delay_ms": 250,
    "delay_jitter_ms": 0,
    "queen_click": True,
}
MODE_LABELS = {"manual": "Manuell (Taste)", "auto": "Automatisch"}


# ====================================================================== Maus
class WinMouse:
    name = "windows"

    def __init__(self):
        import ctypes
        from ctypes import wintypes as wt

        self.ct, self.wt = ctypes, wt
        self.u = ctypes.windll.user32

        ulong_ptr = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wt.LONG),
                ("dy", wt.LONG),
                ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD),
                ("time", wt.DWORD),
                ("dwExtraInfo", ulong_ptr),
            ]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [
                ("type", wt.DWORD),
                ("u", _INPUT_UNION),
            ]

        self.MOUSEINPUT = MOUSEINPUT
        self.INPUT = INPUT
        self.cb_size = ctypes.sizeof(INPUT)

        self.u.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.u.SetCursorPos.restype = wt.BOOL
        self.u.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
        self.u.GetCursorPos.restype = wt.BOOL
        self.u.GetSystemMetrics.argtypes = [ctypes.c_int]
        self.u.GetSystemMetrics.restype = wt.BOOL
        self.u.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        self.u.SendInput.restype = wt.UINT
        self.u.mouse_event.argtypes = [wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ulong_ptr]
        self.u.mouse_event.restype = None

    def _to_abs(self, x, y):
        sw = max(1, self.u.GetSystemMetrics(0))
        sh = max(1, self.u.GetSystemMetrics(1))
        ax = int(round(x * 65535.0 / (sw - 1)))
        ay = int(round(y * 65535.0 / (sh - 1)))
        return ax, ay

    def _send_button(self, x, y, down):
        ax, ay = self._to_abs(x, y)
        flags = (0x0002 if down else 0x0004) | 0x0001 | 0x8000
        self.ct.set_last_error(0)
        inp = self.INPUT(type=0)
        inp.u.mi = self.MOUSEINPUT(ax, ay, 0, flags, 0, 0)
        sent = self.u.SendInput(1, self.ct.byref(inp), self.cb_size)
        err = self.ct.get_last_error()
        if sent != 1:
            self.u.mouse_event(0x0002 if down else 0x0004, int(x), int(y), 0, 0)
            print(f"[WinMouse] SendInput sent={sent} err={err} -> fallback mouse_event")

    def pos(self):
        pt = self.wt.POINT()
        self.u.GetCursorPos(self.ct.byref(pt))
        return pt.x, pt.y

    def move(self, x, y):
        ix, iy = int(round(x)), int(round(y))
        self.u.SetCursorPos(ix, iy)

    def click(self, x, y):
        ix, iy = int(round(x)), int(round(y))
        self.move(ix, iy)
        time.sleep(0.04)
        cur = self.pos()
        print(f"[WinMouse] click target=({ix},{iy}) actual={cur}")
        self._send_button(ix, iy, True)
        time.sleep(0.06)
        self._send_button(ix, iy, False)


class XdoMouse:
    """Linux (X11) über xdotool - hauptsächlich für Tests."""
    name = "xdotool"

    def _run(self, *args):
        return subprocess.run(["xdotool"] + [str(a) for a in args], check=True, capture_output=True, text=True, timeout=10)

    def pos(self):
        out = self._run("getmouselocation", "--shell").stdout
        d = dict(line.split("=") for line in out.split() if "=" in line)
        return int(d["X"]), int(d["Y"])

    def move(self, x, y):
        self._run("mousemove", int(round(x)), int(round(y)))

    def click(self, x, y):
        self._run("mousemove", int(round(x)), int(round(y)), "sleep", "0.03", "mousedown", 1, "sleep", "0.04", "mouseup", 1)


class PyAutoGuiMouse:
    name = "pyautogui"

    def __init__(self):
        import pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        self.p = pyautogui

    def pos(self):
        p = self.p.position()
        return p.x, p.y

    def move(self, x, y):
        self.p.moveTo(x, y)

    def click(self, x, y):
        self.p.moveTo(x, y)
        time.sleep(0.03)
        self.p.click()


def get_backend():
    if sys.platform == "win32":
        return WinMouse()
    if shutil.which("xdotool"):
        return XdoMouse()
    try:
        return PyAutoGuiMouse()
    except Exception:
        return None


# ====================================================================== Tastenkürzel
_NAMED_VK = {"space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "insert": 0x2D, "delete": 0x2E, "home": 0x24,
             "end": 0x23, "pageup": 0x21, "pagedown": 0x22, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
             "pause": 0x13, "scrolllock": 0x91, "backspace": 0x08}
_NAMED_TK = {"space": "space", "enter": "Return", "tab": "Tab", "esc": "Escape", "insert": "Insert", "delete": "Delete",
             "home": "Home", "end": "End", "pageup": "Prior", "pagedown": "Next", "left": "Left", "up": "Up",
             "right": "Right", "down": "Down", "pause": "Pause", "scrolllock": "Scroll_Lock", "backspace": "BackSpace"}
_MODS = {"ctrl": 0x0002, "alt": 0x0001, "shift": 0x0004, "win": 0x0008}
_KEYSYM_TO_NAME = {"space": "space", "Return": "enter", "Tab": "tab", "Escape": "esc", "Insert": "insert",
                   "Delete": "delete", "Home": "home", "End": "end", "Prior": "pageup", "Next": "pagedown",
                   "Left": "left", "Up": "up", "Right": "right", "Down": "down", "Pause": "pause",
                   "Scroll_Lock": "scrolllock", "BackSpace": "backspace"}
_MOD_KEYSYMS = {"Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R", "Meta_L", "Meta_R", "Super_L",
                "Super_R", "Caps_Lock", "Num_Lock", "ISO_Level3_Shift", "Win_L", "Win_R"}


def _split_spec(spec):
    parts = [p for p in spec.replace(" ", "").split("+") if p]
    if not parts:
        raise ValueError("leer")
    mods, key = [], parts[-1]
    for p in parts[:-1]:
        pl = p.lower()
        pl = {"control": "ctrl", "strg": "ctrl"}.get(pl, pl)
        if pl not in _MODS:
            raise ValueError(f"unbekannter Modifier {p}")
        mods.append(pl)
    return mods, key


def parse_hotkey(spec):
    """'ctrl+alt+F8' -> (mod_flags, virtual_key)"""
    mods, key = _split_spec(spec)
    k = key.lower()
    if k in _NAMED_VK:
        vk = _NAMED_VK[k]
    elif len(k) == 1 and k.isalnum():
        vk = ord(k.upper())
    elif k.startswith("f") and k[1:].isdigit() and 1 <= int(k[1:]) <= 24:
        vk = 0x70 + int(k[1:]) - 1
    else:
        raise ValueError(f"Taste {key} wird nicht unterstützt")
    flags = 0
    for m in mods:
        flags |= _MODS[m]
    return flags, vk


def tk_sequence(spec):
    mods, key = _split_spec(spec)
    k = key.lower()
    names = {"ctrl": "Control", "alt": "Alt", "shift": "Shift", "win": "Super"}
    if k in _NAMED_TK:
        ks = _NAMED_TK[k]
    elif k.startswith("f") and k[1:].isdigit():
        ks = "F" + k[1:]
    else:
        ks = k
    return "<" + "-".join([names[m] for m in mods] + [ks]) + ">"


def spec_from_event(e):
    """Tk-Tastenereignis -> Spezifikation ('ctrl+F8'), None bei reinen Modifier-Tasten."""
    ks = e.keysym
    if ks in _MOD_KEYSYMS:
        return None
    if ks in _KEYSYM_TO_NAME:
        key = _KEYSYM_TO_NAME[ks]
    elif len(ks) >= 2 and ks[0] == "F" and ks[1:].isdigit():
        key = ks
    elif len(ks) == 1 and ks.isalnum():
        key = ks.upper()
    else:
        return None
    st = int(e.state)
    mods = []
    if st & 0x4:
        mods.append("ctrl")
    if st & 0x20000 or st & 0x8:
        mods.append("alt")
    if st & 0x1:
        mods.append("shift")
    spec = "+".join(mods + [key])
    try:
        parse_hotkey(spec)
    except ValueError:
        return None
    return spec


class GlobalHotkey:
    """Systemweite Taste (Windows: RegisterHotKey) - funktioniert auch, wenn der Browser den Fokus hat."""

    def __init__(self, callback):
        self.cb = callback
        self.thread = None
        self.tid = None
        self.ok = False

    def start(self, spec):
        self.stop()
        if sys.platform != "win32":
            return False
        mods, vk = parse_hotkey(spec)
        ready = threading.Event()
        self.ok = False
        self.thread = threading.Thread(target=self._run, args=(mods, vk, ready), daemon=True)
        self.thread.start()
        ready.wait(2.0)
        return self.ok

    def _run(self, mods, vk, ready):
        import ctypes
        from ctypes import wintypes as wt
        u, k = ctypes.windll.user32, ctypes.windll.kernel32
        self.tid = k.GetCurrentThreadId()
        self.ok = bool(u.RegisterHotKey(None, 0xC0DE, mods | 0x4000, vk))
        ready.set()
        if not self.ok:
            return
        msg = wt.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:
                try:
                    self.cb()
                except Exception:
                    traceback.print_exc()
        u.UnregisterHotKey(None, 0xC0DE)

    def stop(self):
        if self.thread is not None and self.thread.is_alive() and sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.user32.PostThreadMessageW(self.tid, 0x0012, 0, 0)
                self.thread.join(1.0)
            except Exception:
                pass
        self.thread, self.ok = None, False


# ====================================================================== Einbau in den Analyzer
def _ensure_dpi_awareness():
    """Mausklicks brauchen echte Bildschirmpixel. Muss vor dem Erzeugen des Tk-Fensters passieren."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def install(ns):
    A = ns["Analyzer"]
    if getattr(A, "_am_installed", False):
        return
    _ensure_dpi_awareness()
    tk, ttk = ns["tk"], ns["ttk"]
    FlatButton, ToggleRow = ns["FlatButton"], ns["ToggleRow"]
    PANEL, PANEL2, BORDER, FG, MUTED, WARN = ns["PANEL"], ns["PANEL2"], ns["BORDER"], ns["FG"], ns["MUTED"], ns["WARN"]
    FONT = ns["FONT"]
    sq_to_img = ns["sq_to_img"]
    cfg_path = os.path.join(ns["APP_DIR"], "automove.json")
    orig_ui, orig_snap, orig_pub, orig_close = A._ui, A._snapshot_settings, A._publish, A.close

    def lbl_to_key(labels, text, default):
        for k, v in labels.items():
            if v == text:
                return k
        return default

    # ------------------------------------------------------------ Zustand / Einstellungen
    def am_init(self):
        d = dict(DEFAULTS)
        try:
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as f:
                    d.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
        except Exception:
            traceback.print_exc()
        self._am_enabled = tk.BooleanVar(value=bool(d["enabled"]))
        self._am_mode = tk.StringVar(value=MODE_LABELS.get(d["mode"], MODE_LABELS["manual"]))
        self._am_key = tk.StringVar(value=str(d["key"]))
        self._am_delay = tk.IntVar(value=int(d["delay_ms"]))
        self._am_jitter = tk.IntVar(value=int(d["delay_jitter_ms"]))
        self._am_queen = tk.BooleanVar(value=bool(d["queen_click"]))
        self._am_info = tk.StringVar(value="")
        self._am_state = tk.StringVar(value="")
        self._am_pending = None
        self._am_paused = False
        self._am_done_fen = None
        self._am_lock = threading.Lock()
        self._am_backend = None
        self._am_hotkey = GlobalHotkey(lambda: self.ui(self._am_hotkey_pressed))
        self._am_bind = None
        self._am_capturing = False

    def am_save(self):
        try:
            d = {
                "enabled": bool(self._am_enabled.get()),
                "mode": lbl_to_key(MODE_LABELS, self._am_mode.get(), "manual"),
                "key": self._am_key.get(),
                "delay_ms": max(0, int(self._safe(self._am_delay, 250))),
                "delay_jitter_ms": max(0, int(self._safe(self._am_jitter, 0))),
                "queen_click": bool(self._am_queen.get()),
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
        except Exception:
            traceback.print_exc()

    def safe(self, var, default):
        try:
            return var.get()
        except Exception:
            return default

    # ------------------------------------------------------------ Oberfläche
    def am_build(self):
        parent = self.am_slot
        hdr = tk.Frame(parent, bg=PANEL)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Auto-Zug", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(side="left", padx=(0, 10))
        ToggleRow(hdr, "aktiv", self._am_enabled, self._am_changed).pack(side="left")
        self._am_btn = FlatButton(hdr, "⚙  Einstellungen ▾", lambda: self._am_toggle_body(), kind="ghost", height=24,
                                  padx=10, size=8)
        self._am_btn.pack(side="right")
        self._am_summary = tk.Label(parent, textvariable=self._am_info, bg=PANEL, fg=MUTED, font=(FONT, 8),
                                    justify="left", anchor="w", wraplength=400)
        self._am_summary.pack(fill="x", pady=(4, 0))
        tk.Label(parent, textvariable=self._am_state, bg=PANEL, fg=WARN, font=(FONT, 8, "bold"), justify="left",
                 anchor="w", wraplength=400).pack(fill="x")
        body = self._am_body = tk.Frame(parent, bg=PANEL)
        self._am_body_shown = False
        g = tk.Frame(body, bg=PANEL)
        g.pack(fill="x", pady=(6, 0))

        tk.Label(g, text="Modus", bg=PANEL, fg=MUTED, font=(FONT, 8)).grid(row=0, column=0, sticky="w", pady=2)
        cb = ttk.Combobox(g, textvariable=self._am_mode, values=list(MODE_LABELS.values()), state="readonly",
                          width=15, style="Dark.TCombobox")
        cb.grid(row=0, column=1, sticky="w", padx=(6, 12), pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._am_changed())

        tk.Label(g, text="Taste", bg=PANEL, fg=MUTED, font=(FONT, 8)).grid(row=0, column=2, sticky="w", pady=2)
        kf = tk.Frame(g, bg=PANEL)
        kf.grid(row=0, column=3, sticky="w", padx=(6, 0), pady=2)
        tk.Label(kf, textvariable=self._am_key, bg=PANEL2, fg=FG, font=("Consolas", 9, "bold"), padx=6, pady=1,
                 highlightthickness=1, highlightbackground=BORDER, width=7).pack(side="left")
        FlatButton(kf, "Ändern", self._am_capture_key, kind="ghost", height=24, padx=8, size=8).pack(side="left", padx=5)

        tk.Label(g, text="Verzög. (ms)", bg=PANEL, fg=MUTED, font=(FONT, 8)).grid(row=1, column=0, sticky="w", pady=2)
        sb_d = ttk.Spinbox(g, from_=0, to=5000, increment=50, width=7, textvariable=self._am_delay,
                           command=self._am_changed, style="Dark.TSpinbox")
        sb_d.grid(row=1, column=1, sticky="w", padx=(6, 12), pady=2)
        sb_d.bind("<Return>", lambda e: self._am_changed())
        sb_d.bind("<FocusOut>", lambda e: self._am_changed())

        tk.Label(g, text="Zufall ± (ms)", bg=PANEL, fg=MUTED, font=(FONT, 8)).grid(row=1, column=2, sticky="w", pady=2)
        sb_j = ttk.Spinbox(g, from_=0, to=5000, increment=50, width=7, textvariable=self._am_jitter,
                           command=self._am_changed, style="Dark.TSpinbox")
        sb_j.grid(row=1, column=3, sticky="w", padx=(6, 0), pady=2)
        sb_j.bind("<Return>", lambda e: self._am_changed())
        sb_j.bind("<FocusOut>", lambda e: self._am_changed())

        ToggleRow(body, "Bei Umwandlung die Dame anklicken", self._am_queen, self._am_changed).pack(anchor="w", pady=(5, 0))
        self._am_refresh_info()
        self._am_register()

    def am_toggle_body(self):
        self._am_body_shown = not self._am_body_shown
        if self._am_body_shown:
            self._am_body.pack(fill="x")
            self._am_btn.set("⚙  Einstellungen ▴")
        else:
            self._am_body.pack_forget()
            self._am_btn.set("⚙  Einstellungen ▾")
        self.root.update_idletasks()
        try:
            self.root.geometry(f"{max(self.root.winfo_width(), self.root.winfo_reqwidth())}x{self.root.winfo_reqheight()}")
        except Exception:
            pass

    def am_refresh_info(self):
        mode = lbl_to_key(MODE_LABELS, self._am_mode.get(), "manual")
        key = self._am_key.get()
        base = max(0, int(self._safe(self._am_delay, 250)))
        jitter = max(0, int(self._safe(self._am_jitter, 0)))
        delay_txt = f"{base}±{jitter}ms" if jitter > 0 else f"{base}ms"
        if mode == "manual":
            txt = f"Manuell (Klick–Klick): Taste {key} spielt den Zug ({delay_txt}, global)."
        else:
            txt = f"Automatisch (Klick–Klick): Zug nach {delay_txt}. Taste {key} = Pause / Fortsetzen."
        self._am_info.set(txt)

    def am_changed(self):
        self._am_refresh_info()
        self._am_save()
        self._am_register()
        self.need_analysis = True

    def am_set_state(self, text):
        self.ui(lambda t=text: self._am_state.set(t))

    # ------------------------------------------------------------ Taste
    def am_register(self):
        spec = self._am_key.get()
        if self._am_bind is not None:
            try:
                self.root.unbind(self._am_bind[0], self._am_bind[1])
            except Exception:
                pass
            self._am_bind = None
        self._am_hotkey.stop()
        try:
            parse_hotkey(spec)
        except ValueError as e:
            self._am_state.set(f"Ungültige Taste: {e}")
            return
        ok = False
        if sys.platform == "win32":
            try:
                ok = self._am_hotkey.start(spec)
            except Exception:
                traceback.print_exc()
        if ok:
            self._am_state.set("")
            return
        try:
            seq = tk_sequence(spec)
            fid = self.root.bind(seq, lambda e: (self._am_hotkey_pressed(), "break")[1], add="+")
            self._am_bind = (seq, fid)
            if sys.platform == "win32":
                self._am_state.set(f"Taste {spec} ist von einem anderen Programm belegt - gilt nur bei aktivem Analyzer-Fenster.")
            else:
                self._am_state.set("")
        except Exception as e:
            self._am_state.set(f"Taste konnte nicht registriert werden: {e}")

    def am_capture_key(self):
        if self._am_capturing:
            return
        self._am_capturing = True
        self._am_state.set("Drücke jetzt die gewünschte Taste (Esc = abbrechen) …")

        def handler(e):
            if e.keysym == "Escape":
                spec = ""
            else:
                spec = spec_from_event(e)
                if spec is None:
                    return "break"
            self.root.unbind("<KeyPress>", fid)
            self._am_capturing = False
            if spec:
                self._am_key.set(spec)
                self._am_state.set("")
                self._am_changed()
            else:
                self._am_state.set("Abgebrochen.")
            return "break"

        fid = self.root.bind("<KeyPress>", handler, add="+")
        self.root.focus_force()

    def am_hotkey_pressed(self):
        # Hart blockiert, solange Start nicht aktiv ist oder Auto-Zug aus ist
        if not self.running or not self._am_enabled.get():
            return
        mode = lbl_to_key(MODE_LABELS, self._am_mode.get(), "manual")
        if mode == "manual":
            self._am_trigger()
        else:
            self._am_paused = not self._am_paused
            self.say("Auto-Zug pausiert." if self._am_paused else "Auto-Zug fortgesetzt.")
            self._am_set_state("⏸ Auto-Zug pausiert" if self._am_paused else "")
            if not self._am_paused and self._am_pending:
                self._am_schedule(self._am_pending, manual=False)

    # ------------------------------------------------------------ Ablauf
    def am_on_result(self, r, board, flipped, my_color, key):
        if not self.running:
            return
        s = self.settings
        move = r.get("move")
        if not s.get("am_enabled") or move is None or board.turn != my_color:
            return
        fen = board.fen()
        if fen == self._am_done_fen:
            return
        self._am_pending = dict(move=move, fen=fen, flipped=flipped, my_color=my_color, san=board.san(move))
        if s.get("am_mode") == "auto":
            if self._am_paused:
                self.say(f"Auto-Zug pausiert – bereit: {self._am_pending['san']} (Taste {s.get('am_key')} setzt fort)")
            else:
                self._am_schedule(self._am_pending, manual=False)
        else:
            self.say(f"Auto-Zug bereit: {self._am_pending['san']} – Taste {s.get('am_key')} drücken")

    def am_trigger(self):
        if not self.running:
            return
        p = self._am_pending
        if not p:
            self.say("Auto-Zug: Es ist noch kein Zug berechnet.")
            return
        self._am_schedule(p, manual=True)

    def am_schedule(self, pending, manual):
        if not self.running or self._am_lock.locked():
            return
        threading.Thread(target=self._am_run, args=(pending, manual), daemon=True).start()

    def am_stale(self, pending):
        tr = self.session.tracker
        return (not self.running) or (not tr.synced) or tr.board.fen() != pending["fen"]

    def _am_compute_delay_s(self):
        base = max(0, int(self.settings.get("am_delay", 250)))
        jitter = max(0, int(self.settings.get("am_delay_jitter", 0)))
        ms = base + random.randint(-jitter, jitter) if jitter > 0 else base
        return max(0, ms) / 1000.0

    def am_run(self, pending, manual):
        if not self._am_lock.acquire(blocking=False):
            return
        try:
            attempts = 1 if manual else 2
            for attempt in range(attempts):
                delay = self._am_compute_delay_s()
                end = time.time() + delay
                while time.time() < end:
                    time.sleep(0.02)
                    if self._am_stale(pending):
                        return
                if self._am_stale(pending) or (not manual and self._am_paused):
                    return
                self._am_exec(pending["move"], pending["flipped"])
                self._am_done_fen = pending["fen"]
                self.say(f"Auto-Zug: {pending['san']} gespielt")
                t_end = time.time() + 2.5
                while time.time() < t_end:
                    time.sleep(0.05)
                    if self._am_stale(pending):
                        return
                if attempt + 1 < attempts:
                    self.say("Auto-Zug: Zug nicht erkannt – zweiter Versuch …")
            self.say("Auto-Zug: Der Zug wurde nicht erkannt – bitte selbst ziehen.")
        except Exception as e:
            traceback.print_exc()
            self.say(f"Fehler beim Auto-Zug: {e}")
        finally:
            self._am_lock.release()

    def am_exec(self, move, flipped):
        if self._am_backend is None:
            self._am_backend = get_backend()
        be = self._am_backend
        if be is None:
            raise RuntimeError("Keine Maus-Steuerung verfügbar (Linux: 'xdotool' oder 'pyautogui' installieren).")
        if not self.board_rect:
            raise RuntimeError("Brettbereich unbekannt.")
        s = self.settings
        mon, _, _ = self._monitor_info()
        x0, y0, w, h = self.board_rect
        n = min(w, h)

        def center(sq):
            r, c = sq_to_img(sq, flipped)
            return mon["left"] + x0 + (c + 0.5) * n / 8.0, mon["top"] + y0 + (r + 0.5) * n / 8.0

        (fx, fy), (tx, ty) = center(move.from_square), center(move.to_square)
        old = be.pos()
        be.click(fx, fy)
        time.sleep(0.08)
        be.click(tx, ty)
        if move.promotion:
            if move.promotion == chess.QUEEN and s.get("am_queen", True):
                time.sleep(0.30)
                be.click(tx, ty)
            else:
                self.say("Umwandlung: bitte die Figur selbst auswählen.")
        time.sleep(0.18)
        be.move(*old)

    # ------------------------------------------------------------ Hooks
    def ui_wrapped(self):
        am_init(self)
        orig_ui(self)
        am_build(self)

    def snap_wrapped(self):
        orig_snap(self)
        if getattr(self, "_am_enabled", None) is None:
            return
        s = dict(self.settings)
        try:
            s["am_enabled"] = bool(self._am_enabled.get())
            s["am_mode"] = lbl_to_key(MODE_LABELS, self._am_mode.get(), "manual")
            s["am_key"] = self._am_key.get()
            s["am_queen"] = bool(self._am_queen.get())
            s["am_delay"] = max(0, int(self._am_delay.get()))
            s["am_delay_jitter"] = max(0, int(self._am_jitter.get()))
        except Exception:
            pass
        self.settings = s

    def publish_wrapped(self, r, board, flipped, my_color, key):
        orig_pub(self, r, board, flipped, my_color, key)
        try:
            self._am_on_result(r, board, flipped, my_color, key)
        except Exception:
            traceback.print_exc()

    def close_wrapped(self):
        try:
            self._am_hotkey.stop()
        except Exception:
            pass
        orig_close(self)

    for name, fn in (("_am_save", am_save), ("_safe", safe), ("_am_toggle_body", am_toggle_body),
                     ("_am_refresh_info", am_refresh_info), ("_am_changed", am_changed),
                     ("_am_set_state", am_set_state), ("_am_register", am_register),
                     ("_am_capture_key", am_capture_key), ("_am_hotkey_pressed", am_hotkey_pressed),
                     ("_am_on_result", am_on_result), ("_am_trigger", am_trigger),
                     ("_am_schedule", am_schedule), ("_am_stale", am_stale),
                     ("_am_compute_delay_s", _am_compute_delay_s), ("_am_run", am_run), ("_am_exec", am_exec)):
        setattr(A, name, fn)
    A._ui, A._snapshot_settings, A._publish, A.close = ui_wrapped, snap_wrapped, publish_wrapped, close_wrapped
    A._am_installed = True


# ====================================================================== Einbau per Kommandozeile
SNIPPET = '''try:  # Auto-Zug (optional, Modul auto_move.py)
    import auto_move
    auto_move.install(globals())
except Exception:
    traceback.print_exc()


'''


def install_into(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if "auto_move.install" in src:
        print("Schon eingebaut:", path)
        return
    marker = 'if __name__ == "__main__":'
    i = src.rfind(marker)
    if i < 0:
        print("Konnte die Stelle vor 'if __name__ == \"__main__\":' nicht finden. Bitte von Hand einfügen:\n" + SNIPPET)
        return
    shutil.copyfile(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src[:i] + SNIPPET + src[i:])
    print("Eingebaut in", path, "(Sicherung:", path + ".bak)")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--install":
        install_into(sys.argv[2])
    else:
        print(__doc__)