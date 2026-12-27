# -*- coding: utf-8 -*-
"""
Pre-Move-Kalkulierer für den Chess AI Analyzer (Ordner: ./modules).

- Fügt im Reiter "Einstellungen" einen ToggleRow für Pre-Move hinzu.
- Speichert den Zustand in ./modules/prediction.json.
- Berechnet und zeigt den Pre-Move im Overlay NUR, wenn der Gegner am Zug ist.
"""
import os
import json
import time
import threading
import traceback
import tkinter as tk
import chess
import chess.engine

from vision import UNICODE_PIECES

CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prediction.json")


def _load_enabled():
    try:
        if os.path.isfile(CFG_PATH):
            with open(CFG_PATH, encoding="utf-8") as f:
                return bool(json.load(f).get("enabled", True))
    except Exception:
        traceback.print_exc()
    return True


def _save_enabled(val):
    try:
        os.makedirs(os.path.dirname(CFG_PATH), exist_ok=True)
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump({"enabled": bool(val)}, f, indent=2)
    except Exception:
        traceback.print_exc()


def install(ns):
    A = ns["Analyzer"]
    if getattr(A, "_pm_installed", False):
        return

    ToggleRow = ns["ToggleRow"]
    orig_build_settings = A._build_settings
    orig_scan = A._scan_step
    orig_refresh_ov = A._refresh_overlay
    orig_abort = A._abort_analysis

    def pm_ensure_state(self):
        if getattr(self, "_pm_ready", False):
            return
        self._pm_ready = True
        self._pm_enabled = tk.BooleanVar(master=self.root, value=_load_enabled())
        self._pm_data = None
        self._pm_fen_running = None
        self._pm_gen = 0
        self._pm_cache = {}
        self._pm_block_until = 0.0

    def pm_on_toggle(self):
        pm_ensure_state(self)
        enabled = bool(self._pm_enabled.get())
        _save_enabled(enabled)
        if not enabled:
            self._pm_clear()
        self._refresh_overlay()

    def build_settings_wrapped(self, p):
        pm_ensure_state(self)
        orig_build_settings(self, p)
        ToggleRow(
            p,
            "Pre-Move berechnen & im Overlay zeigen",
            self._pm_enabled,
            self._pm_on_toggle,
        ).pack(fill="x", pady=(4, 0))

    def pm_clear(self):
        pm_ensure_state(self)
        self._pm_gen += 1
        self._pm_fen_running = None
        self._pm_data = None

    def abort_wrapped(self):
        orig_abort(self)
        self._pm_clear()

    def pm_worker(self, gen, board, flipped, my_color, fen, settings):
        try:
            with self.engine_lock:
                if gen != self._pm_gen or not self.running or not bool(self._pm_enabled.get()):
                    return
                self._ensure_engine(settings.get("engine_path", ""))
                info = self.engine.analyse(board, chess.engine.Limit(depth=10, time=0.25))
                if gen != self._pm_gen or not self.running or not bool(self._pm_enabled.get()):
                    return

                pv = list(info.get("pv") or [])
                if not pv:
                    return

                opp_move = pv[0]
                premove = pv[1] if len(pv) > 1 else None

                if premove is None:
                    after = board.copy()
                    after.push(opp_move)
                    if not after.is_game_over():
                        info2 = self.engine.analyse(after, chess.engine.Limit(depth=8, time=0.15))
                        pv2 = list(info2.get("pv") or [])
                        premove = pv2[0] if pv2 else None

                if gen != self._pm_gen or not self.running or not bool(self._pm_enabled.get()) or premove is None:
                    return

                after = board.copy()
                after.push(opp_move)
                if premove not in after.legal_moves:
                    return

                opp_san = board.san(opp_move)
                pm_san = after.san(premove)
                piece = after.piece_at(premove.from_square)
                glyph = UNICODE_PIECES.get(piece.symbol(), "") if piece else ""

                data = dict(
                    fen=fen,
                    flipped=flipped,
                    opp_move=opp_move,
                    premove=premove,
                    opp_san=opp_san,
                    pm_san=pm_san,
                    big=f"{glyph} {pm_san}".strip(),
                    cap=f"Pre-Move auf {opp_san} · {chess.square_name(premove.from_square)} → {chess.square_name(premove.to_square)}",
                )

                self._pm_cache = {fen: data}
                self._pm_data = data
                self._pm_fen_running = None

                def show():
                    tr = self.session.tracker
                    if not tr.synced or tr.board.fen() != fen or tr.board.turn == my_color:
                        return
                    self.best_san.set(data["big"])
                    self.best_move_label.set(data["cap"])
                    self.best_text.set(f"Erwartet: {opp_san}  →  Pre-Move: {pm_san}")
                    self.status.set(f"Pre-Move bereit: {pm_san} (falls Gegner {opp_san} spielt)")
                    self._refresh_overlay()

                self.ui(show)
        except Exception:
            if gen == self._pm_gen:
                self._pm_fen_running = None
                self._pm_block_until = time.time() + 1.5
            traceback.print_exc()

    def scan_wrapped(self):
        orig_scan(self)
        pm_ensure_state(self)
        if not self.running or not bool(self._pm_enabled.get()):
            if self._pm_data is not None or self._pm_fen_running is not None:
                self._pm_clear()
            return
        tr = self.session.tracker
        if not tr.synced or tr.board.is_game_over():
            if self._pm_data is not None:
                self._pm_clear()
            return

        board = tr.board
        my_color = chess.BLACK if tr.flipped else chess.WHITE

        # Wenn ICH am Zug bin -> Pre-Move sofort verwerfen
        if board.turn == my_color:
            if self._pm_data is not None or self._pm_fen_running is not None:
                self._pm_clear()
            return

        fen = board.fen()
        if self._pm_data and self._pm_data["fen"] == fen:
            return
        if fen == self._pm_fen_running:
            return

        cached = self._pm_cache.get(fen)
        if cached is not None:
            self._pm_data = cached

            def show_cached():
                if tr.synced and tr.board.fen() == fen and tr.board.turn != my_color:
                    self.best_san.set(cached["big"])
                    self.best_move_label.set(cached["cap"])
                    self.best_text.set(f"Erwartet: {cached['opp_san']}  →  Pre-Move: {cached['pm_san']}")
                    self._refresh_overlay()

            self.ui(show_cached)
            return

        if time.time() < self._pm_block_until:
            return

        self._pm_gen += 1
        gen = self._pm_gen
        self._pm_fen_running = fen
        self.say("Berechne Pre-Move …")
        threading.Thread(
            target=self._pm_worker,
            args=(gen, board.copy(), tr.flipped, my_color, fen, dict(self.settings)),
            daemon=True,
        ).start()

    def refresh_overlay_wrapped(self):
        pm_ensure_state(self)
        tr = self.session.tracker
        if bool(self._pm_enabled.get()) and self.overlay_on.get() and self.board_rect and tr.synced:
            my_color = chess.BLACK if tr.flipped else chess.WHITE
            if tr.board.turn != my_color:
                pm = self._pm_data
                if pm is not None and pm["fen"] == tr.board.fen():
                    try:
                        mon, _, _ = self._monitor_info()
                        x, y, w, h = self.board_rect
                        n = min(w, h)
                        opp = pm["opp_move"] if self.show_reply.get() else None
                        self.overlay.show(
                            (int(mon["left"] + x), int(mon["top"] + y), n, n),
                            tr.flipped,
                            pm["premove"],
                            opp,
                        )
                        return
                    except Exception:
                        traceback.print_exc()
                if self.overlay.visible:
                    self.overlay.hide()
                return

        orig_refresh_ov(self)

    A._build_settings = build_settings_wrapped
    A._pm_on_toggle = pm_on_toggle
    A._pm_clear = pm_clear
    A._pm_worker = pm_worker
    A._abort_analysis = abort_wrapped
    A._scan_step = scan_wrapped
    A._refresh_overlay = refresh_overlay_wrapped
    A._pm_installed = True