# -*- coding: utf-8 -*-
"""
Chess AI Analyzer (modularisierte Hauptdatei).

Lädt Kernkomponenten aus ./modules und optionale Zusatzmodule (prediction.py, auto_move.py).
"""
import os
import sys
import json
import time
import threading
import queue
import traceback
import importlib.util

import numpy as np
import cv2
import mss
import chess
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
RESOURCE_DIR = getattr(sys, "_MEIPASS", APP_DIR)
MODULES_DIR = os.path.join(APP_DIR, "modules")
CONFIG = os.path.join(APP_DIR, "config.json")
TEMPLATES = os.path.join(APP_DIR, "templates.npz")
DEBUG_DIR = os.path.join(APP_DIR, "debug")
PIECE_DIR = os.path.join(RESOURCE_DIR, "piece_assets")

if os.path.isdir(MODULES_DIR) and MODULES_DIR not in sys.path:
    sys.path.insert(0, MODULES_DIR)

from vision import BOARD_PX, SYMS, BoardVision, img_to_sq, sq_to_img, looks_like_start
from board_detect import detect_board, refine_board_rect
from tracker import Session
from overlay import BoardOverlay
from widgets import (
    BG, PANEL, PANEL2, BORDER, FG, MUTED, ACCENT, ACCENT_H, DANGER, WARN, BLUE,
    FONT, MONO, make_app_icon, apply_dark_theme, StatusVar, FlatButton, ToggleRow, Chip,
)
from engine import ELO_PRESETS, find_stockfish, EngineManager
from ui import UIMixin

SPEEDS = {"Maximal": 0.02, "Schnell": 0.04, "Normal": 0.1, "Sparsam": 0.4}


class Analyzer(UIMixin):
    def __init__(self, root):
        self.root = root
        root.title("Chess AI Analyzer")
        self.running = False
        self.board_rect = None
        self._icon_holder = {}
        self._piece_cache = {}
        self._piece_photo_cache = {}
        for sym in SYMS:
            side = "w" if sym.isupper() else "b"
            asset = os.path.join(PIECE_DIR, f"{side}_{sym.lower()}.png")
            if os.path.isfile(asset):
                self._piece_cache[sym] = Image.open(asset).convert("RGBA")

        self.vision = BoardVision()
        self.session = Session(self.vision)
        self.ui_q = queue.Queue()
        self.settings = {}
        self.state_lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.scan_busy = threading.Lock()
        self.engine_mgr = EngineManager(self.engine_lock)
        self._tls = threading.local()

        self.need_analysis = True
        self.analyzed_key = None
        self._best = None
        self.consecutive_errors = 0
        self.overlay = BoardOverlay(root)
        self._an_gen = 0
        self._an_key_running = None
        self._cur_an = None
        self._an_cache = {}
        self._an_block_until = 0.0
        self._last_thumb = None
        self._last_obs = None
        self._lost_count = 0
        self._auto_last = 0.0
        self._auto_busy = False
        self._last_say = None
        self._last_turn_txt = None
        self._last_chip_t = 0.0
        self._win_rect = (0, 0, 0, 0)

        self.engine_path = tk.StringVar()
        self.orientation_mode = tk.StringVar(value="auto")
        self.detected_side = tk.StringVar(value="")
        self.status = StatusVar("Bereit · Auto-Einrichtung starten oder direkt auf Start klicken.")
        self.eval_text = tk.StringVar(value="")
        self.eval_val = tk.StringVar(value="—")
        self.best_text = tk.StringVar(value="")
        self.best_san = tk.StringVar(value="—")
        self.best_move_label = tk.StringVar(value="Noch keine Analyse")
        self.engine_disp = tk.StringVar(value="nicht ausgewählt")
        self.overlay_on = tk.BooleanVar(value=False)
        self.show_reply = tk.BooleanVar(value=True)
        self.auto_mode = tk.BooleanVar(value=True)
        self.turn_text = tk.StringVar(value="")
        self.fen = tk.StringVar(value="—")
        self.elo_mode = tk.StringVar(value="1500 (Mittel)")
        self.speed_mode = tk.StringVar(value="Schnell")
        self.wait_opponent_move = tk.BooleanVar(value=True)
        self.monitor_idx = tk.IntVar(value=1)

        self._load_config()
        found = find_stockfish(APP_DIR, self.engine_path.get())
        if found:
            self.engine_path.set(found)

        self._ui()
        root.update_idletasks()
        w, h = root.winfo_reqwidth(), root.winfo_reqheight()
        root.geometry(f"{w}x{h}")
        root.minsize(w, h)
        self._snapshot_settings()
        self._draw_board(None, False, None)
        if self.vision.ready and self.board_rect:
            self.status.set("Muster geladen · Start drücken, um die Stellung live zu verfolgen.")
        self._sync_run_button()
        self._poll_ui()

    @property
    def engine(self):
        return self.engine_mgr.engine

    @engine.setter
    def engine(self, val):
        self.engine_mgr.engine = val

    def _ensure_engine(self, path=None):
        self.engine_mgr.ensure(path or self.settings.get("engine_path", ""))

    def _configure_strength(self, use_limit, uci_elo):
        self.engine_mgr.configure_strength(use_limit, uci_elo)

    def _toggle_run(self):
        self.stop() if self.running else self.start()

    def _on_overlay_toggle(self):
        if self.overlay_on.get() and not BoardOverlay.supported():
            self.overlay_on.set(False)
            messagebox.showinfo("Overlay", "Das Overlay ist aktuell nur unter Windows verfügbar.")
        self._save()
        self._refresh_overlay()

    def _on_reply_toggle(self):
        self._save()
        self.need_analysis = True
        self._an_cache = {}

    def _on_elo_change(self):
        self._save()
        self.need_analysis = True
        self.status.set(f"Elo geändert auf: {self.elo_mode.get()}")

    def _on_wait_change(self):
        self._save()
        self.need_analysis = True

    def _refresh_overlay(self):
        best = self._best
        want = bool(self.overlay_on.get()) and self.board_rect and best is not None and self.session.tracker.synced
        if not want:
            if self.overlay.visible:
                self.overlay.hide()
            return
        try:
            mon, _, _ = self._monitor_info()
            x, y, w, h = self.board_rect
            n = min(w, h)
            reply = best[1] if self.show_reply.get() else None
            self.overlay.show((int(mon["left"] + x), int(mon["top"] + y), n, n), self.session.tracker.flipped, best[0], reply)
        except Exception:
            traceback.print_exc()

    @property
    def last_best_move(self):
        return self._best[0] if self._best else None

    @property
    def last_reply_move(self):
        return self._best[1] if self._best else None

    def _clear_best(self):
        self._best = None

    def ui(self, fn):
        self.ui_q.put(fn)

    def say(self, text):
        if text != self._last_say:
            self._last_say = text
            self.ui(lambda t=text: self.status.set(t))

    def _poll_ui(self):
        try:
            while True:
                fn = self.ui_q.get_nowait()
                try:
                    fn()
                except Exception:
                    traceback.print_exc()
        except queue.Empty:
            pass
        self._snapshot_settings()
        self._win_rect = (self.root.winfo_rootx(), self.root.winfo_rooty(), self.root.winfo_width(), self.root.winfo_height())
        self._refresh_overlay()
        now = time.time()
        if now - self._last_chip_t > 0.4:
            self._last_chip_t = now
            self._update_chips()
        self.root.after(50, self._poll_ui)

    def _snapshot_settings(self):
        s = dict(self.settings) if self.settings else {}
        for key, var, conv in (
            ("speed", self.speed_mode, str), ("orientation", self.orientation_mode, str),
            ("elo", self.elo_mode, str), ("wait", self.wait_opponent_move, bool),
            ("engine_path", self.engine_path, str), ("monitor", self.monitor_idx, int),
            ("reply", self.show_reply, bool), ("auto", self.auto_mode, bool),
            ("overlay", self.overlay_on, bool),
        ):
            try:
                s[key] = conv(var.get())
            except Exception:
                pass
        s["monitor"] = max(1, s.get("monitor", 1))
        self.settings = s

    def _load_config(self):
        if os.path.exists(CONFIG):
            try:
                with open(CONFIG, encoding="utf-8") as f:
                    d = json.load(f)
                rect = d.get("board_rect")
                if isinstance(rect, list) and len(rect) == 4:
                    self.board_rect = [int(v) for v in rect]
                self.engine_path.set(d.get("engine_path", ""))
                if d.get("elo_mode") in ELO_PRESETS:
                    self.elo_mode.set(d["elo_mode"])
                self.wait_opponent_move.set(bool(d.get("wait_opponent_move", True)))
                if d.get("speed") in SPEEDS:
                    self.speed_mode.set(d["speed"])
                if d.get("orientation_mode") in ("auto", "white", "black"):
                    self.orientation_mode.set(d["orientation_mode"])
                self.monitor_idx.set(int(d.get("monitor", 1)))
                self.overlay_on.set(bool(d.get("overlay_on", False)))
                self.show_reply.set(bool(d.get("show_reply", True)))
                self.auto_mode.set(bool(d.get("auto_mode", True)))
            except Exception:
                traceback.print_exc()
        if os.path.exists(TEMPLATES):
            try:
                with np.load(TEMPLATES, allow_pickle=False) as z:
                    self.vision.from_arrays({k: z[k] for k in z.files})
                    self.detected_side.set("Schwarz unten" if self.vision.flipped_learned else "Weiß unten")
            except Exception:
                traceback.print_exc()
                self.vision = BoardVision()
                self.session = Session(self.vision)

    def _save(self):
        try:
            mon = int(self.monitor_idx.get())
        except Exception:
            mon = 1
        d = {
            "board_rect": self.board_rect,
            "engine_path": self.engine_path.get(),
            "elo_mode": self.elo_mode.get(),
            "wait_opponent_move": bool(self.wait_opponent_move.get()),
            "speed": self.speed_mode.get(),
            "orientation_mode": self.orientation_mode.get(),
            "monitor": mon,
            "overlay_on": bool(self.overlay_on.get()),
            "show_reply": bool(self.show_reply.get()),
            "auto_mode": bool(self.auto_mode.get()),
        }
        try:
            with open(CONFIG, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
        except Exception:
            traceback.print_exc()

    def _save_templates(self):
        try:
            np.savez_compressed(TEMPLATES, **self.vision.to_arrays())
        except Exception:
            traceback.print_exc()

    def choose_engine(self):
        p = filedialog.askopenfilename(title="Stockfish auswählen", filetypes=[("Windows Programme", "*.exe"), ("Alle Dateien", "*.*")])
        if p:
            self.engine_path.set(p)
            self._save()
            self._abort_analysis()
            self.engine_mgr.close()
            self._an_cache = {}
            self.need_analysis = True

    def _sct(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            sct = (getattr(mss, "MSS", None) or mss.mss)()
            self._tls.sct = sct
        return sct

    def _monitor_info(self):
        mons = self._sct().monitors
        n = len(mons) - 1
        idx = min(max(1, int(self.settings.get("monitor", 1))), max(1, n))
        return mons[idx], idx, n

    def _run_hidden(self, fn):
        ov = self.overlay
        if not (ov.visible and not ov.excluded):
            return fn()
        if threading.current_thread() is threading.main_thread():
            ov.hide_temp()
            self.root.update_idletasks()
        else:
            ev = threading.Event()
            self.ui(lambda: (ov.hide_temp(), ev.set()))
            ev.wait(1.0)
        time.sleep(0.05)
        try:
            return fn()
        finally:
            ov.show_temp() if threading.current_thread() is threading.main_thread() else self.ui(ov.show_temp)

    def _grab_screen(self):
        return self._run_hidden(lambda: cv2.cvtColor(np.array(self._sct().grab(self._monitor_info()[0])), cv2.COLOR_BGRA2BGR))

    def _grab_board(self):
        def raw():
            if not self.board_rect:
                raise RuntimeError("Brettbereich fehlt.")
            x, y, w, h = self.board_rect
            n = min(w, h)
            mon, _, _ = self._monitor_info()
            if x < 0 or y < 0 or x + n > mon["width"] or y + n > mon["height"]:
                raise RuntimeError("Ausgewählter Brettbereich liegt außerhalb des Bildschirms (Monitor prüfen).")
            box = {"left": int(mon["left"] + x), "top": int(mon["top"] + y), "width": int(n), "height": int(n)}
            img = cv2.cvtColor(np.array(self._sct().grab(box)), cv2.COLOR_BGRA2BGR)
            return cv2.resize(img, (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)

        return self._run_hidden(raw)

    def capture(self):
        return self._grab_board()

    def select_board(self):
        self._snapshot_settings()
        self.root.iconify()
        self.root.update()
        time.sleep(0.4)
        try:
            mon = self._sct().monitors[min(max(1, self.settings["monitor"]), len(self._sct().monitors) - 1)]
            shot = cv2.cvtColor(np.array(self._sct().grab(mon)), cv2.COLOR_BGRA2BGR)
        except Exception as e:
            self.root.deiconify()
            messagebox.showerror("Screenshot", f"Bildschirm konnte nicht gelesen werden:\n{e}")
            return
        h, w = shot.shape[:2]
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry(f"{w}x{h}+{mon['left']}+{mon['top']}")
        win.update()
        cw, ch = max(1, win.winfo_width()), max(1, win.winfo_height())
        sx, sy = w / cw, h / ch
        im = Image.fromarray(cv2.cvtColor(shot, cv2.COLOR_BGR2RGB))
        if (cw, ch) != (w, h):
            im = im.resize((cw, ch), Image.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        c = tk.Canvas(win, width=cw, height=ch, highlightthickness=0, cursor="crosshair")
        c.pack(fill="both", expand=True)
        c.create_image(0, 0, image=photo, anchor="nw")
        c.image = photo
        c.create_rectangle(0, 0, cw, 55, fill="#111", outline="")
        c.create_text(15, 15, anchor="nw", fill="white", font=(FONT, 15, "bold"),
                      text="Rechteck um die 8×8 Felder ziehen (rastet ein) · ESC = Abbrechen")
        win.focus_force()
        state = {"p": None, "id": None}

        def close():
            win.destroy()
            self.root.deiconify()

        def up(e):
            if not state["p"]:
                return
            x1, y1 = state["p"]
            x, y = int(min(x1, e.x) * sx), int(min(y1, e.y) * sy)
            ww, hh = int(abs(e.x - x1) * sx), int(abs(e.y - y1) * sy)
            if ww > 180 and hh > 180 and 0.8 < ww / hh < 1.25:
                n = min(ww, hh)
                rect = [x, y, n, n]
                r = refine_board_rect(shot, (x, y, ww, hh))
                if r is not None:
                    rect = [r[0], r[1], r[2], r[2]]
                self.board_rect = rect
                self._last_obs = self._last_thumb = None
                self._save()
                self.session.reset()
                self.status.set(f"Brettbereich gespeichert: {rect[2]}×{rect[3]} px")
                close()
            else:
                state["p"] = None
                if state["id"]:
                    c.delete(state["id"])
                messagebox.showwarning("Auswahl", "Bitte ein (annähernd) quadratisches Rechteck ziehen.")

        c.bind("<Button-1>", lambda e: state.update(p=(e.x, e.y), id=c.create_rectangle(e.x, e.y, e.x, e.y, outline="#4da3ff", width=3)))
        c.bind("<B1-Motion>", lambda e: state["p"] and state["id"] and c.coords(state["id"], *state["p"], e.x, e.y))
        c.bind("<ButtonRelease-1>", up)
        win.bind("<Escape>", lambda e: close())
        c.bind("<Button-3>", lambda e: close())

    def _after_learn(self, flipped, info, label, quiet=False):
        with self.state_lock:
            self.session.start_new(flipped)
        self._last_obs = self._last_thumb = None
        self._abort_analysis()
        self.need_analysis = True
        self.analyzed_key = None
        self._an_cache = {}
        self._clear_best()
        self._lost_count = 0
        self.detected_side.set("Schwarz unten" if flipped else "Weiß unten")
        if self.orientation_mode.get() != "auto":
            self.orientation_mode.set("auto")
        self._save_templates()
        self._save()
        self._show_tracker_board()
        self.status.set(f"{label} gelernt · Figuren {info['pieces_ok']}/32, leer {info['empty_ok']}/32.")
        if not quiet and (info["pieces_ok"] < 32 or info["empty_ok"] < 32):
            messagebox.showwarning("Gelernt – mit Vorbehalt",
                                   f"Selbsttest: Figuren {info['pieces_ok']}/32, leere Felder {info['empty_ok']}/32.")

    def learn_current_board(self):
        try:
            self._snapshot_settings()
            screen = self._grab_screen()
            if self.board_rect:
                x, y, w, h = self.board_rect
                r = refine_board_rect(screen, (x, y, w, h))
                if r is not None:
                    self.board_rect = [r[0], r[1], r[2], r[2]]
                    self._save()
            x, y, w, h = self.board_rect
            n = min(w, h)
            img = cv2.resize(screen[y: y + n, x: x + n], (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)
            with self.state_lock:
                flipped, info = self.vision.learn(img)
        except Exception as e:
            messagebox.showerror("Fehler", str(e))
            return
        self._after_learn(flipped, info, "Aktuelles Startbrett")

    def auto_setup(self):
        if self._auto_busy:
            return "busy"
        self._auto_busy = True
        try:
            mons = self._sct().monitors
            order = list(range(1, len(mons)))
            cur = int(self.settings.get("monitor", 1))
            if cur in order:
                order.remove(cur)
                order.insert(0, cur)
            for idx in order:
                full = self._run_hidden(lambda i=idx: cv2.cvtColor(np.array(self._sct().grab(mons[i])), cv2.COLOR_BGRA2BGR))
                wx, wy, ww, wh = self._win_rect
                r = detect_board(full, exclude=[(wx - mons[idx]["left"], wy - mons[idx]["top"], ww, wh)])
                if r:
                    x, y, s, _ = r
                    self.board_rect = [x, y, s, s]
                    self.settings = {**self.settings, "monitor": idx}
                    self.ui(lambda i=idx: (self.monitor_idx.set(i), self._save()))
                    img = cv2.resize(full[y: y + s, x: x + s], (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)
                    if looks_like_start(img)[0] and not self.vision.ready:
                        backup = self.vision.to_arrays() if self.vision.ready else None
                        with self.state_lock:
                            flipped, info = self.vision.learn(img)
                        if info["pieces_ok"] == 32 and info["empty_ok"] == 32:
                            self.ui(lambda: self._after_learn(flipped, info, "Automatisch", quiet=True))
                            return "learned"
                        if backup is not None:
                            self.vision.from_arrays(backup)
                        else:
                            self.vision.ready = False
                    self.say(f"Brett gefunden · Monitor {idx} · {s} px")
                    return "ok"
            self.say("Kein Schachbrett gefunden.")
            return "no_board"
        except Exception as e:
            traceback.print_exc()
            self.say(f"Fehler bei der Auto-Einrichtung: {e}")
            return "error"
        finally:
            self._auto_busy = False

    def auto_setup_click(self):
        self.status.set("Suche Schachbrett auf allen Monitoren …")
        threading.Thread(target=self.auto_setup, daemon=True).start()

    def _auto_tick(self):
        if self._auto_busy:
            return True
        now = time.time()
        if not self.board_rect and now - self._auto_last >= 1.0:
            self._auto_last = now
            self.say("Suche Schachbrett …")
            self.auto_setup()
            return True
        if not self.vision.ready and self.board_rect and now - self._auto_last >= 0.4:
            self._auto_last = now
            try:
                img = self._grab_board()
            except RuntimeError:
                self.board_rect = None
                return True
            if looks_like_start(img)[0]:
                with self.state_lock:
                    flipped, info = self.vision.learn(img)
                if info["pieces_ok"] == 32 and info["empty_ok"] == 32:
                    self.ui(lambda: self._after_learn(flipped, info, "Automatisch", quiet=True))
            return True
        return False

    def reset_round(self):
        with self.state_lock:
            self.session.reset()
        self._last_obs = self._last_thumb = None
        self._abort_analysis()
        self.need_analysis = True
        self.analyzed_key = None
        self._clear_best()
        self.status.set("Stellung wird beim nächsten Scan neu eingelesen.")

    def start(self):
        if self.running:
            return
        if not self.vision.ready and not self.auto_mode.get():
            messagebox.showinfo("Muster fehlen", "Bitte zuerst 'Muster lernen' ausführen.")
            return
        self.running = True
        self._sync_run_button()
        self.status.set("Live-Scan läuft …")
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        self._sync_run_button()
        self.status.set("Live-Scan gestoppt.")

    def scan_once(self):
        self.need_analysis = True
        threading.Thread(target=self._scan_guarded, daemon=True).start()

    def _loop(self):
        while self.running:
            t0 = time.perf_counter()
            self._scan_guarded()
            end = t0 + SPEEDS.get(self.settings.get("speed", "Schnell"), 0.04)
            while self.running and time.perf_counter() < end:
                time.sleep(0.01)

    def _scan_guarded(self):
        if not self.scan_busy.acquire(blocking=False):
            return
        try:
            self._scan_step()
            self.consecutive_errors = 0
        except Exception as e:
            self.consecutive_errors += 1
            if not isinstance(e, RuntimeError):
                traceback.print_exc()
            self.say(f"Fehler: {e}")
        finally:
            self.scan_busy.release()

    def _frame_step(self):
        img = self._grab_board()
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
        with self.state_lock:
            if self._last_obs is not None and self._last_thumb is not None and int(np.abs(thumb - self._last_thumb).max()) <= 5:
                obs = self._last_obs
            else:
                obs = self.vision.observe(img)
                self._last_obs, self._last_thumb = obs, thumb
            return self.session.step(obs, self.settings.get("orientation", "auto"))

    def _scan_step(self):
        if self.settings.get("auto") and self._auto_tick():
            return
        if not self.vision.ready:
            raise RuntimeError("Noch keine Muster gelernt.")
        if not self.board_rect:
            raise RuntimeError("Brettbereich fehlt.")
        res = self._frame_step()
        tries = 0
        while res["kind"] in ("pending", "syncing") and tries < 14:
            time.sleep(0.03)
            res = self._frame_step()
            tries += 1
        kind = res["kind"]
        tracker = self.session.tracker
        if kind in ("moved", "newgame", "resynced"):
            self._abort_analysis()
            self.need_analysis = True
            self._clear_best()
            self._show_tracker_board()
        if not tracker.synced:
            return
        board = tracker.board
        my_color = chess.BLACK if tracker.flipped else chess.WHITE
        t_txt = f"Am Zug: {'Weiß' if board.turn == chess.WHITE else 'Schwarz'} ({'du' if board.turn == my_color else 'Gegner'})"
        if t_txt != self._last_turn_txt:
            self._last_turn_txt = t_txt
            self.ui(lambda s=t_txt: self.turn_text.set(s))
        if board.is_game_over():
            return
        if bool(self.settings.get("wait", True)) and board.turn != my_color:
            if self.need_analysis:
                self.need_analysis = False
                self._clear_best()
                self._show_tracker_board()
                self.ui(lambda: (self.best_san.set("—"), self.best_move_label.set("Gegner ist am Zug"), self.best_text.set("")))
            return
        key = (board.fen(), self.settings.get("elo"), my_color)
        if not (self.need_analysis or key != self.analyzed_key) or key == self._an_key_running:
            return
        cached = self._an_cache.get(key)
        if cached is not None:
            self._publish(cached, board.copy(), tracker.flipped, my_color, key)
            return
        if time.time() < self._an_block_until:
            return
        self.say("Berechne Zug …")
        self._abort_analysis()
        gen = self._an_gen
        self._an_key_running = key
        self.need_analysis = False
        threading.Thread(target=self._analysis_worker, args=(gen, board.copy(), tracker.flipped, my_color, key, dict(self.settings)),
                         daemon=True).start()

    def _abort_analysis(self):
        self._an_gen += 1
        self._an_key_running = None
        if self._cur_an is not None:
            try:
                self._cur_an.stop()
            except Exception:
                pass

    def _analysis_worker(self, gen, board, flipped, my_color, key, settings):
        try:
            with self.engine_lock:
                if gen != self._an_gen:
                    return
                res = self.engine_mgr.think(board, my_color, settings, lambda a: setattr(self, "_cur_an", a), lambda: gen != self._an_gen)
            if res is None or gen != self._an_gen:
                return
            self._an_cache = {key: res}
            self._publish(res, board, flipped, my_color, key)
        except Exception as e:
            if gen == self._an_gen:
                self._an_key_running = None
                self.need_analysis = True
                self._an_block_until = time.time() + 2.0
                self.say(f"Fehler: {e}")

    def _publish(self, r, board, flipped, my_color, key):
        self.analyzed_key = key
        self.need_analysis = False
        self._an_key_running = None
        self._best = (r["move"], r["reply"]) if r["move"] is not None else None
        fen = board.fen()
        side_name = "Weiß" if r["side_white"] else "Schwarz"

        def show():
            self.eval_val.set(r["val"])
            self.eval_text.set(f"für {side_name} · Elo {r['elo']}")
            self.best_san.set(r["big"])
            self.best_move_label.set(r["cap"])
            self.best_text.set(r["pv_text"] or "Keine Fortsetzung verfügbar")
            self.fen.set(fen)
            self.draw_bar(r["bar"], r["side_white"])
            self._draw_board(board, flipped, r["move"])
            self._update_moves(board)
            self.status.set("Analyse aktuell.")
            self._refresh_overlay()

        self.ui(show)

    def _show_tracker_board(self):
        tr = self.session.tracker
        if tr.synced:
            b, fl, bm = tr.board.copy(), tr.flipped, self.last_best_move
            self.ui(lambda: (self._draw_board(b, fl, bm), self.fen.set(b.fen()), self._update_moves(b)))

    def save_debug(self):
        try:
            self._snapshot_settings()
            img = self.capture()
            os.makedirs(DEBUG_DIR, exist_ok=True)
            png = os.path.join(DEBUG_DIR, f"{time.strftime('%Y%m%d_%H%M%S')}_brett.png")
            cv2.imencode(".png", img)[1].tofile(png)
            self.status.set(f"Debug gespeichert: {png}")
        except Exception as e:
            messagebox.showerror("Debug", str(e))

    def close(self):
        self.running = False
        self._abort_analysis()
        self.overlay.destroy()
        self.engine_mgr.close()
        self.root.destroy()


def _load_optional_modules(ns):
    for mod_name in ("prediction", "auto_move"):
        path = next((p for p in (os.path.join(MODULES_DIR, f"{mod_name}.py"), os.path.join(APP_DIR, f"{mod_name}.py")) if os.path.isfile(p)), None)
        if not path:
            continue
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, "install"):
                    mod.install(ns)
        except Exception:
            traceback.print_exc()


def main():
    root = tk.Tk()
    app = Analyzer(root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


_load_optional_modules(globals())


if __name__ == "__main__":
    main()
