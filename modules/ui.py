# -*- coding: utf-8 -*-
"""Oberfläche des Analyzers (wird als Mixin in Analyzer eingebunden)."""
import os
import tkinter as tk
from tkinter import ttk
import chess
from PIL import Image, ImageDraw, ImageFont, ImageTk

import widgets as W
from widgets import (BG, PANEL, PANEL2, BORDER, FG, MUTED, ACCENT, ACCENT_H, DANGER, WARN, BLUE,
                     FONT, SERIF, MONO, px)
from vision import img_to_sq, sq_to_img, piece_art
from engine import ELO_PRESETS

LIGHT, DARK = "#e8dcc2", "#8b6a50"
HI_LIGHT, HI_DARK = "#e6c878", "#b8914a"
IVORY, EBONY = "#efe6d2", "#3a322d"


def _font(size):
    for name in ("seguisb.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class UIMixin:
    def _card(self, parent):
        return tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)

    def _label(self, parent, text=None, var=None, fg=MUTED, size=10, family=FONT, **kw):
        opts = dict(textvariable=var) if var is not None else dict(text=text)
        return tk.Label(parent, bg=parent.cget("bg"), fg=fg, font=(family, size), **opts, **kw)

    def _ui(self):
        W.apply_dark_theme(self.root, self._icon_holder)
        root_f = tk.Frame(self.root, bg=BG)
        root_f.pack(fill="both", expand=True, padx=px(22), pady=px(16))

        top = tk.Frame(root_f, bg=BG)
        top.pack(fill="x", pady=(0, px(14)))
        self._logo = ImageTk.PhotoImage(W.make_app_icon(px(38)))
        tk.Label(top, image=self._logo, bg=BG).pack(side="left")
        self._label(top, "Chess AI Analyzer", fg=FG, size=18, family=SERIF).pack(side="left", padx=px(12))
        self.run_btn = W.FlatButton(top, "Analyse starten", self._toggle_run, kind="primary", height=34, minwidth=160)
        self.run_btn.pack(side="right")

        bottom = tk.Frame(root_f, bg=BG)
        bottom.pack(side="bottom", fill="x", pady=(px(12), 0))
        self.dot = self._label(bottom, "●", size=9)
        self.dot.pack(side="left", anchor="n", pady=px(2))
        self.status_lbl = self._label(bottom, "", anchor="w", justify="left", wraplength=px(820))
        self.status_lbl.pack(side="left", fill="x", expand=True, padx=px(8))
        self.status._cb = self._render_status
        self._render_status(self.status.get())

        body = tk.Frame(root_f, bg=BG)
        body.pack(fill="both", expand=True)

        # Brett
        left = self._card(body)
        left.pack(side="left", anchor="n")
        pad = tk.Frame(left, bg=PANEL)
        pad.pack(padx=px(14), pady=px(14))
        fit = self.root.winfo_screenheight() - px(270)
        self.board_size = max(360, min(px(480), fit)) // 8 * 8
        self.bar = tk.Canvas(pad, width=px(10), height=self.board_size, bg=PANEL, highlightthickness=0, bd=0)
        self.bar.grid(row=0, column=0, padx=(0, px(10)))
        self._bar_adv, self._bar_white = 0.0, True
        self.bar.bind("<Configure>", lambda e: self.draw_bar(self._bar_adv, self._bar_white))
        self.board_canvas = tk.Canvas(pad, width=self.board_size, height=self.board_size, bg=PANEL,
                                      highlightthickness=0, bd=0)
        self.board_canvas.grid(row=0, column=1)
        info = tk.Frame(pad, bg=PANEL)
        info.grid(row=1, column=1, sticky="ew", pady=(px(10), 0))
        self._label(info, var=self.turn_text, fg=FG).pack(side="left")
        self._label(info, var=self.detected_side).pack(side="right")

        right = tk.Frame(body, bg=BG, width=px(430))
        right.pack(side="left", fill="both", expand=True, padx=(px(16), 0))

        # Bester Zug
        hero = self._card(right)
        hero.pack(fill="x")
        tk.Frame(hero, bg=ACCENT, height=px(2)).pack(fill="x")
        h = tk.Frame(hero, bg=PANEL)
        h.pack(fill="x", padx=px(18), pady=px(12))
        self._label(h, var=self.best_move_label, anchor="w").pack(fill="x")
        row = tk.Frame(h, bg=PANEL)
        row.pack(fill="x")
        self._label(row, var=self.best_san, fg=FG, size=38, family=SERIF).pack(side="left")
        self._label(row, var=self.eval_val, fg=ACCENT_H, size=20, family=SERIF).pack(side="right")
        self._label(h, var=self.eval_text, size=9, anchor="e").pack(fill="x")
        self.pv_label = self._label(h, var=self.best_text, fg=FG, size=10, family=MONO,
                                    anchor="nw", justify="left", height=2, wraplength=px(390))
        self.pv_label.pack(fill="x", pady=(px(8), 0))
        hero.bind("<Configure>", lambda e: self.pv_label.configure(wraplength=max(200, e.width - px(40))))

        # Reiter
        box = self._card(right)
        box.pack(fill="both", expand=True, pady=(px(12), 0))
        tabs = W.Tabs(box, ["Partie", "Einrichtung", "Einstellungen", "Auto-Zug"])
        tabs.pack(fill="both", expand=True)
        self._build_game(tabs.pages["Partie"])
        self._build_setup(tabs.pages["Einrichtung"])
        self._build_settings(tabs.pages["Einstellungen"])
        self.am_slot = tabs.pages["Auto-Zug"]

        self.engine_path.trace_add("write", lambda *a: self.engine_disp.set(
            os.path.basename(self.engine_path.get().strip()) or "nicht ausgewählt"))
        self._update_chips()
        self._update_moves(None)
        self.root.bind("<F2>", lambda e: (self.overlay_on.set(not self.overlay_on.get()), self._on_overlay_toggle()))

    def _build_game(self, p):
        actions = tk.Frame(p, bg=PANEL)
        actions.pack(side="bottom", fill="x")
        for text, cmd in (("Jetzt scannen", self.scan_once), ("Neu einlesen", self.reset_round),
                          ("Debug speichern", self.save_debug)):
            W.FlatButton(actions, text, cmd, kind="ghost", padx=10, size=8).pack(side="left", padx=(0, px(6)))
        tk.Entry(p, textvariable=self.fen, state="readonly", readonlybackground=PANEL2, fg=MUTED, relief="flat",
                 bd=0, highlightthickness=0, font=(MONO, 9)).pack(side="bottom", fill="x", ipady=px(5), pady=px(8))
        self.moves_box = tk.Text(p, height=7, width=1, bg=PANEL, fg=FG, relief="flat", bd=0, font=(MONO, 11),
                                 highlightthickness=0, state="disabled", cursor="arrow", spacing1=px(3),
                                 tabs=(px(48), px(150)))
        self.moves_box.tag_configure("nr", foreground=MUTED)
        self.moves_box.pack(fill="both", expand=True)

    def _build_setup(self, p):
        W.FlatButton(p, "Brett suchen und Figuren lernen", self.auto_setup_click,
                     kind="primary", height=36).pack(fill="x")
        self.chip_board, self.chip_pat, self.chip_eng = W.Chip(p), W.Chip(p), W.Chip(p)
        for c in (self.chip_board, self.chip_pat, self.chip_eng):
            c.pack(anchor="w", pady=(px(12), 0))
        self._label(p, "Manuell einrichten", anchor="w").pack(fill="x", pady=(px(22), px(6)))
        man = tk.Frame(p, bg=PANEL)
        man.pack(fill="x")
        for text, cmd in (("Brett wählen", self.select_board), ("Muster lernen", self.learn_current_board),
                          ("Stockfish wählen", self.choose_engine)):
            W.FlatButton(man, text, cmd, kind="ghost", padx=10, size=8).pack(side="left", padx=(0, px(6)))

    def _build_settings(self, p):
        g = tk.Frame(p, bg=PANEL)
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)
        rows = (("Spielstärke", self.elo_mode, ELO_PRESETS, self._on_elo_change),
                ("Scan-Tempo", self.speed_mode, ["Maximal", "Schnell", "Normal", "Sparsam"], self._save),
                ("Brettlage", self.orientation_mode, ["auto", "white", "black"], self._save))
        for i, (text, var, values, cmd) in enumerate(rows):
            self._label(g, text).grid(row=i, column=0, sticky="w", pady=px(3))
            cb = ttk.Combobox(g, textvariable=var, values=values, state="readonly", style="Dark.TCombobox",
                              font=(FONT, 10))
            cb.grid(row=i, column=1, sticky="ew", padx=(px(14), 0), pady=px(3))
            cb.bind("<<ComboboxSelected>>", lambda e, f=cmd: f())
        self._label(g, "Monitor").grid(row=3, column=0, sticky="w", pady=px(3))
        ttk.Spinbox(g, from_=1, to=8, textvariable=self.monitor_idx, command=self._save, style="Dark.TSpinbox",
                    font=(FONT, 10)).grid(row=3, column=1, sticky="ew", padx=(px(14), 0), pady=px(3))
        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", pady=px(10))
        for text, var, cmd in (
                ("Brett automatisch suchen und lernen", self.auto_mode, self._save),
                ("Nur analysieren, wenn ich am Zug bin", self.wait_opponent_move, self._on_wait_change),
                ("Pfeil-Overlay auf dem Brett (F2)", self.overlay_on, self._on_overlay_toggle),
                ("Erwartete Antwort als zweiten Pfeil", self.show_reply, self._on_reply_toggle)):
            W.ToggleRow(p, text, var, cmd).pack(fill="x", pady=px(4))

    # ------------------------------------------------------------ Anzeige
    def _update_chips(self):
        if self.board_rect:
            self.chip_board.set(f"Brett gefunden, Monitor {self.settings.get('monitor', 1)}, "
                                f"{min(self.board_rect[2], self.board_rect[3])} px", ACCENT)
        else:
            self.chip_board.set("Brett fehlt", WARN)
        ready = self.vision.ready
        self.chip_pat.set("Figurenmuster gelernt" if ready else "Figurenmuster fehlen", ACCENT if ready else WARN)
        p = self.engine_path.get().strip()
        ok = bool(p) and os.path.isfile(p)
        self.chip_eng.set("Stockfish bereit" if ok else "Stockfish fehlt", ACCENT if ok else DANGER)

    def _update_moves(self, board):
        rows = []
        if board is not None and board.move_stack:
            try:
                tmp = board.root()
                for mv in board.move_stack:
                    nr, white = tmp.fullmove_number, tmp.turn == chess.WHITE
                    san = tmp.san(mv)
                    tmp.push(mv)
                    if white or not rows:
                        rows.append([nr, san if white else "…", "" if white else san])
                    else:
                        rows[-1][2] = san
            except Exception:
                rows = []
        if rows == getattr(self, "_moves_rows", None):
            return
        self._moves_rows = rows
        box = self.moves_box
        box.configure(state="normal")
        box.delete("1.0", "end")
        for i, (nr, w, b) in enumerate(rows):
            box.insert("end", ("\n" if i else "") + f"{nr}.", "nr")
            box.insert("end", f"\t{w}\t{b}")
        if not rows:
            box.insert("end", "Noch keine Züge", "nr")
        box.configure(state="disabled")
        box.see("end")

    def _render_status(self, text):
        low = text.lower()
        if low.startswith("fehler") or "fehlt" in low:
            col = DANGER
        elif any(k in low for k in ("übersprungen", "unklar", "nicht erkennbar", "hinweis", "vorbehalt")):
            col = WARN
        elif any(k in low for k in ("warte", "berechne", "änderung erkannt", "eingelesen –", "wird eingelesen")):
            col = BLUE
        else:
            col = ACCENT if self.running else MUTED
        try:
            self.status_lbl.configure(text=text)
            self.dot.configure(fg=col)
        except tk.TclError:
            pass

    def _sync_run_button(self):
        if self.running:
            self.run_btn.set("Analyse stoppen", "danger")
        else:
            self.run_btn.set("Analyse starten", "primary")

    def _draw_board(self, board, flipped, best_move):
        k, size = 3, self.board_size
        sq = size * k // 8
        img = Image.new("RGBA", (sq * 8, sq * 8))
        d = ImageDraw.Draw(img)
        font = _font(int(sq * 0.17))
        marks = set()
        if best_move is not None:
            marks = {sq_to_img(best_move.from_square, flipped), sq_to_img(best_move.to_square, flipped)}
        for r in range(8):
            for c in range(8):
                light = (r + c) % 2 == 0
                x, y = c * sq, r * sq
                fill = (HI_LIGHT if light else HI_DARK) if (r, c) in marks else (LIGHT if light else DARK)
                d.rectangle((x, y, x + sq, y + sq), fill=fill)
                ink = DARK if light else LIGHT
                square = img_to_sq(r, c, flipped)
                if c == 0:
                    d.text((x + sq * .06, y + sq * .04), str(chess.square_rank(square) + 1), font=font, fill=ink)
                if r == 7:
                    d.text((x + sq * .82, y + sq * .77), "abcdefgh"[chess.square_file(square)], font=font, fill=ink)
                piece = board.piece_at(square) if board is not None else None
                if piece:
                    sym, ps = piece.symbol(), int(sq * 0.92)
                    key = (sym, ps)
                    if key not in self._piece_photo_cache:
                        src = self._piece_cache.get(sym)
                        self._piece_photo_cache[key] = (src.resize((ps, ps), Image.LANCZOS) if src is not None
                                                        else piece_art(sym, ps))
                    off = (sq - ps) // 2
                    img.alpha_composite(self._piece_photo_cache[key], (x + off, y + off))
        if best_move is not None:
            (r1, c1), (r2, c2) = sq_to_img(best_move.from_square, flipped), sq_to_img(best_move.to_square, flipped)
            a = complex((c1 + .5) * sq, (r1 + .5) * sq)
            b = complex((c2 + .5) * sq, (r2 + .5) * sq)
            u = (b - a) / abs(b - a)
            n, base = u * 1j, b - u * sq * .38
            layer = Image.new("RGBA", img.size)
            pts = (a + n * sq * .07, base + n * sq * .07, base + n * sq * .2, b,
                   base - n * sq * .2, base - n * sq * .07, a - n * sq * .07)
            ImageDraw.Draw(layer).polygon([(p.real, p.imag) for p in pts], fill=(46, 112, 96, 215))
            img.alpha_composite(layer)
        self._board_photo = ImageTk.PhotoImage(img.resize((size, size), Image.LANCZOS), master=self.root)
        self.board_canvas.delete("all")
        self.board_canvas.create_image(0, 0, anchor="nw", image=self._board_photo)

    def draw_bar(self, adv, side_is_white=True):
        """Unterer Teil der Leiste = eigene Seite, in deren Figurenfarbe."""
        self._bar_adv, self._bar_white = adv, side_is_white
        c = self.bar
        c.delete("all")
        w, h = px(10), self.board_size
        split = int(h * (0.5 - max(-1.0, min(1.0, adv)) / 2))
        mine, other = (IVORY, EBONY) if side_is_white else (EBONY, IVORY)
        c.create_rectangle(0, 0, w, h, fill=other, outline="")
        c.create_rectangle(0, split, w, h, fill=mine, outline="")
        c.create_line(0, h // 2, w, h // 2, fill=ACCENT, width=px(2))
