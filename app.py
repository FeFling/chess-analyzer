# -*- coding: utf-8 -*-
"""
Chess AI Analyzer (v2)

Liest ein Schachbrett vom Bildschirm, verfolgt die Partie (legale Züge) und lässt Stockfish den besten Zug berechnen.

Wichtigste Änderungen gegenüber v1:
  * Neue Felderkennung (hintergrund-unabhängig: Kanten-/Struktur-Merkmale + Farbmerkmale, mit Selbsttest)
  * Partieverfolgung mit python-chess: erkannte Änderungen werden nur als LEGALER Zug akzeptiert
    (kein Wegfallen/Hinzukommen von Figuren mehr durch Pfeile, Zughinweise, Hervorhebungen, Koordinaten ...)
  * Korrekte FENs (Rochaderechte, en passant, Zugrecht) -> Stockfish kann rochieren
  * Brettauswahl rastet automatisch auf das 8x8-Raster ein; DPI-/Mehrmonitor-fest
  * Elo-Begrenzung wirkt jetzt wirklich (bestmove statt stärkster PV-Zeile)
  * Thread-sichere Oberfläche, Muster in templates.npz statt riesiger config.json
"""
import os
import sys
import json
import time
import math
import threading
import queue
import ctypes
import subprocess
import traceback

import numpy as np
import cv2
import mss
import chess
import chess.engine
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(APP_DIR, "config.json")
TEMPLATES = os.path.join(APP_DIR, "templates.npz")
REFERENCE = os.path.join(APP_DIR, "reference_board.webp")
DEBUG_DIR = os.path.join(APP_DIR, "debug")

# ====================================================================== Bilderkennung
BOARD_PX = 640          # Brett wird immer auf 640x640 normalisiert
CELL_PX = BOARD_PX // 8
N = 64                  # Auflösung der Feld-Features
SYMS = "PNBRQKpnbrqk"
SYM_IDX = {s: i for i, s in enumerate(SYMS)}
WHITE_IDX = np.array([i for i, s in enumerate(SYMS) if s.isupper()])
BLACK_IDX = np.array([i for i, s in enumerate(SYMS) if s.islower()])
UNICODE_PIECES = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}


def img_to_sq(r, c, flipped):
    """Bildzeile/-spalte (0 = oben/links) -> python-chess Feld."""
    if not flipped:
        return chess.square(c, 7 - r)
    return chess.square(7 - c, r)


def sq_to_img(sq, flipped):
    f, rk = chess.square_file(sq), chess.square_rank(sq)
    if not flipped:
        return 7 - rk, f
    return rk, 7 - f


_SQ_TO_CELL = {
    False: np.array([sq_to_img(s, False)[0] * 8 + sq_to_img(s, False)[1] for s in range(64)]),
    True: np.array([sq_to_img(s, True)[0] * 8 + sq_to_img(s, True)[1] for s in range(64)]),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _make_window():
    ax = np.linspace(-1.0, 1.0, N, dtype=np.float32)
    w1 = 0.15 + 0.85 * np.clip((1.0 - np.abs(ax)) / 0.45, 0.0, 1.0)
    return np.outer(w1, w1).astype(np.float32)


WINDOW = _make_window()
# zentraler Streifen: liegt bei (fast) jeder Figur im Figurenkörper
CORE = (slice(20, 47), slice(27, 38))
COLOR_GAIN = 8.0
STRUCT_SIGMA = 1.8
LUMA_GAIN = 3.0
FILL_WIN = (slice(14, 54), slice(16, 48))


class Obs:
    """Beobachtung eines Brettbildes (alle Arrays in Bild-Reihenfolge: Zeile*8+Spalte)."""
    __slots__ = ("occ", "pwhite", "scores", "ratio", "simmax", "luma")

    def __init__(self, occ, pwhite, scores, ratio, simmax, luma):
        self.occ, self.pwhite, self.scores = occ, pwhite, scores
        self.ratio, self.simmax, self.luma = ratio, simmax, luma


class BoardVision:
    def __init__(self):
        self.ready = False
        self.T = None            # (nt, N*N) normierte Strukturvektoren
        self.T_sym = None        # (nt,) Index in SYMS
        self.n_min = 1.0
        self.e_ref = 1.0
        self.e_thr = 0.2
        self.luma_thr = 128.0
        self.luma_scale = 30.0
        self.sim_gate = 0.35
        self.e_sym = np.full(12, 0.4)
        self.flipped_learned = False

    # ------------------------------------------------------------------ Bild -> Felder
    @staticmethod
    def cells(img):
        out = np.empty((64, N, N, 3), np.uint8)
        pad = int(CELL_PX * 0.04)
        for r in range(8):
            for c in range(8):
                y0, x0 = r * CELL_PX, c * CELL_PX
                crop = img[y0 + pad: y0 + CELL_PX - pad, x0 + pad: x0 + CELL_PX - pad]
                out[r * 8 + c] = cv2.resize(crop, (N, N), interpolation=cv2.INTER_AREA)
        return out

    @staticmethod
    def _features(cell):
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(gray, (0, 0), 0.8)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        mag = cv2.magnitude(gx, gy)
        energy = float((mag * WINDOW).sum()) / 1000.0
        m = np.sqrt(mag)
        s = cv2.GaussianBlur(m * WINDOW, (0, 0), STRUCT_SIGMA)
        vec = (s - s.mean()).ravel()
        core_g = gray[CORE]
        flat = mag[CORE] < 6.0
        luma = float(np.median(core_g[flat])) if int(flat.sum()) >= 30 else float(np.median(core_g))
        gb = cv2.GaussianBlur(gray, (0, 0), 1.5)
        gv = ((gb - float((gb * WINDOW).sum() / WINDOW.sum())) * WINDOW).ravel()
        gv = gv / max(float(np.linalg.norm(gv)), 1e-6)
        # Füllfarbe: flache Pixel im Figurenbereich, die sich vom lokalen Hintergrund unterscheiden
        ring = np.concatenate([cell[:4].reshape(-1, 3), cell[-4:].reshape(-1, 3),
                               cell[:, :4].reshape(-1, 3), cell[:, -4:].reshape(-1, 3)])
        bgc = np.median(ring, axis=0).astype(np.float32)
        dist = np.sqrt(((cell.astype(np.float32) - bgc) ** 2).sum(axis=2))
        sel = (mag[FILL_WIN] < 6.0) & (dist[FILL_WIN] > 30.0)
        fill = float(np.median(gray[FILL_WIN][sel])) if int(sel.sum()) >= 25 else float("nan")
        return vec, energy, luma, gv, fill

    # ------------------------------------------------------------------ Lernen
    def learn(self, img):
        """Lernt aus einem Bild der Grundstellung. Gibt (flipped, selftest-dict) zurück."""
        cells = self.cells(img)
        feats = [self._features(c) for c in cells]
        lumas = np.array([f[2] for f in feats]).reshape(8, 8)
        top = float(np.median(lumas[[0, 1]]))
        bot = float(np.median(lumas[[6, 7]]))
        if abs(top - bot) < 35:
            raise ValueError("Weiße und schwarze Figuren lassen sich nicht unterscheiden – "
                             "ist das Brett wirklich in der Grundstellung und der Ausschnitt korrekt?")
        flipped = top > bot
        start = chess.Board()
        labels = []
        for r in range(8):
            for c in range(8):
                p = start.piece_at(img_to_sq(r, c, flipped))
                labels.append(p.symbol() if p else None)

        vecs, syms, gvecs, fills = [], [], [], []
        piece_e, empty_e, w_l, b_l, norms = [], [], [], [], []
        for i, (vec, e, luma, gv, fill) in enumerate(feats):
            lab = labels[i]
            if lab is None:
                empty_e.append(e)
                continue
            n = float(np.linalg.norm(vec))
            norms.append(n)
            piece_e.append(e)
            vecs.append(vec / max(n, 1e-6))
            gvecs.append(gv)
            fills.append(fill)
            syms.append(SYM_IDX[lab])
            (w_l if lab.isupper() else b_l).append(luma)

        self.T = np.array(vecs, np.float32)
        self.G = np.array(gvecs, np.float32)
        self.T_fill = np.array(fills, np.float32)
        self.T_sym = np.array(syms, np.int32)
        self.n_min = 0.5 * float(np.median(norms))
        self.e_ref = float(np.median(piece_e))
        emax = max(empty_e) / self.e_ref
        pmin = min(piece_e) / self.e_ref
        self.e_thr = float(np.clip(math.sqrt(max(emax, 0.04) * max(pmin, 1e-3)), 0.08, 0.30))
        self.e_sym = np.full(12, self.e_thr * 2.0, np.float64)
        for k in range(12):
            vals = [pe / self.e_ref for pe, sy in zip(piece_e, syms) if sy == k]
            if vals:
                self.e_sym[k] = min(vals)
        wm, bm = float(np.median(w_l)), float(np.median(b_l))
        self.luma_thr = 0.5 * (wm + bm)
        self.luma_scale = max(12.0, (wm - bm) / 7.0)

        # Leave-one-out-Ähnlichkeit -> Gate gegen Phantome
        loo = []
        for i in range(len(self.T)):
            mask = (self.T_sym == self.T_sym[i])
            mask[i] = False
            if mask.any():
                loo.append(float((self.T[mask] @ self.T[i]).max()))
        self.sim_gate = float(np.clip(0.7 * np.median(loo), 0.3, 0.65)) if loo else 0.5
        self.flipped_learned = flipped
        self.ready = True

        # Selbsttest
        obs = self.observe(img)
        pieces_ok = empty_ok = 0
        for i in range(64):
            lab = labels[i]
            if lab is None:
                empty_ok += int(obs.occ[i] < 0.5)
            else:
                pred = SYMS[int(np.argmax(obs.scores[i]))]
                pieces_ok += int(obs.occ[i] >= 0.5 and pred == lab)
        info = dict(pieces_ok=pieces_ok, empty_ok=empty_ok, wm=wm, bm=bm,
                    e_ratio_empty_max=emax, e_ratio_piece_min=pmin, e_thr=self.e_thr,
                    sim_gate=self.sim_gate)
        return flipped, info

    # ------------------------------------------------------------------ Beobachten
    def observe(self, img):
        if not self.ready:
            raise RuntimeError("Noch keine Muster gelernt.")
        cells = self.cells(img)
        feats = [self._features(c) for c in cells]
        V = np.array([f[0] for f in feats], np.float32)          # (64, N*N)
        energy = np.array([f[1] for f in feats], np.float32)
        luma = np.array([f[2] for f in feats], np.float32)
        norms = np.linalg.norm(V, axis=1)
        sims = (V @ self.T.T) / np.maximum(norms, self.n_min)[:, None]   # (64, nt)
        sim_sym = np.full((64, 12), -1.0, np.float32)
        for k in range(12):
            m = self.T_sym == k
            if m.any():
                sim_sym[:, k] = sims[:, m].max(axis=1)
        simmax = sim_sym.max(axis=1)
        ratio = energy / self.e_ref
        thr = np.clip(0.5 * self.e_sym[sim_sym.argmax(axis=1)], 0.06, 0.35)
        occ_e = _sigmoid(np.log((ratio + 1e-6) / thr) / 0.3)
        occ_s = _sigmoid((simmax - self.sim_gate) / 0.06)
        occ = (occ_e * occ_s).astype(np.float32)
        # Farbe: Graustufen-Korrelation weiß- vs. schwarz-Variante desselben Figurentyps
        Vg = np.array([f[3] for f in feats], np.float32)
        gc = Vg @ self.G.T
        g_sym = np.full((64, 12), -1.0, np.float32)
        for k in range(12):
            m = self.T_sym == k
            if m.any():
                g_sym[:, k] = gc[:, m].max(axis=1)
        dcol = g_sym[:, :6] - g_sym[:, 6:]                       # >0 -> weiß
        fill = np.array([f[4] for f in feats], np.float32)
        dl = np.zeros((64, 6), np.float32)
        for t in range(6):
            rw = self.T_fill[self.T_sym == t]
            rb = self.T_fill[self.T_sym == t + 6]
            rw, rb = rw[~np.isnan(rw)], rb[~np.isnan(rb)]
            if len(rw) and len(rb):
                with np.errstate(invalid="ignore"):
                    dw = np.abs(fill[:, None] - rw[None, :]).min(axis=1)
                    db = np.abs(fill[:, None] - rb[None, :]).min(axis=1)
                dl[:, t] = np.nan_to_num(np.clip((db - dw) / 60.0, -1.0, 1.0))
        pw_t = _sigmoid(dcol * COLOR_GAIN + dl * LUMA_GAIN)      # (64, 6) je Figurentyp
        type_sim = np.maximum(sim_sym[:, :6], sim_sym[:, 6:])
        best_t = type_sim.argmax(axis=1)
        pwhite = np.clip(pw_t[np.arange(64), best_t], 0.02, 0.98).astype(np.float32)
        color_term = np.concatenate([2 * pw_t - 1, 1 - 2 * pw_t], axis=1)
        scores = sim_sym + 0.35 * color_term
        luma = luma
        return Obs(occ, pwhite, scores.astype(np.float32), ratio, simmax, luma)

    # ------------------------------------------------------------------ Persistenz
    def to_arrays(self):
        return dict(T=self.T, G=self.G, T_fill=self.T_fill, T_sym=self.T_sym,
                    params=np.array([self.n_min, self.e_ref, self.e_thr, self.luma_thr,
                                     self.luma_scale, self.sim_gate, float(self.flipped_learned)], np.float64),
                    e_sym=np.asarray(self.e_sym, np.float64))

    def from_arrays(self, d):
        self.T = d["T"].astype(np.float32)
        self.G = d["G"].astype(np.float32)
        self.T_fill = d["T_fill"].astype(np.float32)
        self.T_sym = d["T_sym"].astype(np.int32)
        p = d["params"]
        (self.n_min, self.e_ref, self.e_thr, self.luma_thr,
         self.luma_scale, self.sim_gate) = [float(x) for x in p[:6]]
        self.flipped_learned = bool(p[6])
        self.e_sym = np.asarray(d["e_sym"], np.float64)
        self.ready = True


# ====================================================================== Stellung ohne Vorwissen
START_COUNTS = {"Q": 1, "R": 2, "B": 2, "N": 2}


def _alt_symbol(sq, scores, order, cur_sym, banned=""):
    """Nächstbeste Figur gleicher Farbe (nie König/Bauer auf Grundreihe), oder None."""
    for j in order[sq]:
        s = SYMS[j]
        if s == cur_sym or s in banned or s.isupper() != cur_sym.isupper() or s in "Kk":
            continue
        if s in "Pp" and chess.square_rank(sq) in (0, 7):
            continue
        return s
    return None


def free_position(obs, flipped):
    """Figurenverteilung (dict Feld -> Symbol) aus einer Beobachtung, mit Plausibilitäts-Reparatur."""
    idx = _SQ_TO_CELL[flipped]
    scores = obs.scores[idx]
    occ = obs.occ[idx] >= 0.5
    order = np.argsort(-scores, axis=1)
    pos = {sq: SYMS[order[sq, 0]] for sq in range(64) if occ[sq]}

    for sq, s in list(pos.items()):                 # Bauern auf Grundreihen
        if s in "Pp" and chess.square_rank(sq) in (0, 7):
            alt = _alt_symbol(sq, scores, order, s)
            if alt:
                pos[sq] = alt
            else:
                del pos[sq]

    for ksym in ("K", "k"):                         # genau ein König je Farbe
        sqs = [sq for sq, s in pos.items() if s == ksym]
        if len(sqs) > 1:
            keep = max(sqs, key=lambda q: scores[q, SYM_IDX[ksym]])
            for sq in sqs:
                if sq != keep:
                    alt = _alt_symbol(sq, scores, order, ksym)
                    if alt:
                        pos[sq] = alt
                    else:
                        del pos[sq]
        elif not sqs:
            cands = [sq for sq, s in pos.items() if s.isupper() == ksym.isupper()
                     and not (chess.square_rank(sq) in (0, 7) and False)]
            if cands:
                best = max(cands, key=lambda q: scores[q, SYM_IDX[ksym]] - scores[q, SYM_IDX[pos[q]]])
                pos[best] = ksym

    for white in (True, False):                     # Stückzahlen
        for _ in range(24):
            mine = {sq: s for sq, s in pos.items() if s.isupper() == white}
            cnt = {}
            for s in mine.values():
                cnt[s.upper()] = cnt.get(s.upper(), 0) + 1
            pawns = cnt.get("P", 0)
            extras = sum(max(0, cnt.get(k, 0) - v) for k, v in START_COUNTS.items())
            over = None
            if len(mine) > 16:
                over = [sq for sq, s in mine.items() if s.upper() != "K"]
            elif pawns > 8:
                over = [sq for sq, s in mine.items() if s.upper() == "P"]
            elif pawns + extras > 8:
                over = [sq for sq, s in mine.items()
                        if s.upper() in START_COUNTS and cnt[s.upper()] > START_COUNTS[s.upper()]]
            if not over:
                break
            sq = min(over, key=lambda q: scores[q, SYM_IDX[pos[q]]])
            if len(mine) > 16:
                del pos[sq]
            else:
                alt = _alt_symbol(sq, scores, order, pos[sq], banned="Pp" if pawns > 8 else "")
                if alt:
                    pos[sq] = alt
                else:
                    del pos[sq]
    return pos


def orientation_score(pos):
    """>0, wenn Weiß eher unten liegt (Heuristik wie im Original, feldbasiert)."""
    sc = 0.0
    for sq, s in pos.items():
        rank = chess.square_rank(sq)
        w = (3.5 - rank) / 3.5
        sc += w * (2.0 if s.upper() == "K" else 1.0) * (1 if s.isupper() else -1)
    return sc


def position_to_board(pos, prefer_turn):
    """Baut ein chess.Board (Rochaderechte geschätzt). Rückgabe (board|None, turn_is_certain_guess)."""
    b = chess.Board(None)
    for sq, s in pos.items():
        b.set_piece_at(sq, chess.Piece.from_symbol(s))
    rights = 0
    if b.piece_at(chess.E1) == chess.Piece(chess.KING, True):
        if b.piece_at(chess.H1) == chess.Piece(chess.ROOK, True):
            rights |= chess.BB_H1
        if b.piece_at(chess.A1) == chess.Piece(chess.ROOK, True):
            rights |= chess.BB_A1
    if b.piece_at(chess.E8) == chess.Piece(chess.KING, False):
        if b.piece_at(chess.H8) == chess.Piece(chess.ROOK, False):
            rights |= chess.BB_H8
        if b.piece_at(chess.A8) == chess.Piece(chess.ROOK, False):
            rights |= chess.BB_A8
    b.castling_rights = rights
    for turn in (prefer_turn, not prefer_turn):
        b.turn = turn
        if b.is_valid():
            return b, turn == prefer_turn
    return None, False


# ====================================================================== Partieverfolgung
class Decision:
    __slots__ = ("kind", "undo", "moves", "gain", "margin", "mismatch", "flipped", "key")

    def __init__(self, kind, undo=0, moves=(), gain=0.0, margin=0.0, mismatch=0, flipped=None):
        self.kind, self.undo, self.moves = kind, undo, list(moves)
        self.gain, self.margin, self.mismatch, self.flipped = gain, margin, mismatch, flipped
        self.key = (kind, undo, tuple(m.uci() for m in self.moves), flipped)


class GameTracker:
    """Verfolgt die Partie: bestimmt aus (Belegung, Farbe) je Feld, welcher legale Zug gespielt wurde."""
    EPS = 0.03
    TAU_GAIN = 3.0
    TAU_MARGIN = 1.2
    PLY_PENALTY = 0.8
    NEWGAME_PENALTY = 3.0

    def __init__(self):
        self.board = None
        self.flipped = False
        self.turn_uncertain = False

    @property
    def synced(self):
        return self.board is not None

    def start_new(self, flipped):
        self.board = chess.Board()
        self.flipped = bool(flipped)
        self.turn_uncertain = False

    def set_board(self, board, flipped, turn_uncertain=False):
        self.board = board
        self.flipped = bool(flipped)
        self.turn_uncertain = turn_uncertain

    def _ll(self, obs, flipped):
        idx = _SQ_TO_CELL[flipped]
        occ, pw = obs.occ[idx], obs.pwhite[idx]
        p = np.stack([1.0 - occ, occ * pw, occ * (1.0 - pw)], axis=1)
        return np.log(np.clip(p, self.EPS, 1.0))

    @staticmethod
    def _state(board):
        st = np.zeros(64, np.int8)
        for sq in chess.scan_forward(board.occupied_co[chess.WHITE]):
            st[sq] = 1
        for sq in chess.scan_forward(board.occupied_co[chess.BLACK]):
            st[sq] = 2
        return st

    @staticmethod
    def _delta(LL, cur, cw, cb, w, b):
        d = 0.0
        for sq in chess.scan_forward((cw ^ w) | (cb ^ b)):
            new = 1 if (w >> sq) & 1 else (2 if (b >> sq) & 1 else 0)
            d += LL[sq, new] - LL[sq, cur[sq]]
        return d

    def infer(self, obs, fixed_orientation=None):
        board = self.board
        LL = self._ll(obs, self.flipped)
        cur = self._state(board)
        mismatch = int((LL.argmax(axis=1) != cur).sum())
        if mismatch == 0:
            return Decision("same")
        cw, cb = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
        cands = []          # (score, kind, undo, moves, flipped, occ_key)
        seen = set()

        def add(score, kind, undo, moves, flipped, w, b):
            key = (kind, w, b, flipped)
            if key in seen:
                return
            seen.add(key)
            cands.append((score, kind, undo, list(moves), flipped, (w, b)))

        pen = self.PLY_PENALTY
        work = board.copy()
        bases = [(0, work, [])]
        if self.turn_uncertain:
            alt = board.copy(stack=False)
            alt.push(chess.Move.null())
            bases.append((0, alt, [chess.Move.null()]))
        for undo, bd, pre in bases:
            for mv1 in list(bd.legal_moves):
                bd.push(mv1)
                w, b = bd.occupied_co[chess.WHITE], bd.occupied_co[chess.BLACK]
                add(self._delta(LL, cur, cw, cb, w, b) - pen, "moves", undo, pre + [mv1], None, w, b)
                for mv2 in list(bd.legal_moves):
                    bd.push(mv2)
                    w2, b2 = bd.occupied_co[chess.WHITE], bd.occupied_co[chess.BLACK]
                    add(self._delta(LL, cur, cw, cb, w2, b2) - 2 * pen, "moves", undo, pre + [mv1, mv2], None, w2, b2)
                    bd.pop()
                bd.pop()
        # Züge zurücknehmen / ersetzen
        wk = board.copy()
        for k in (1, 2):
            if not wk.move_stack:
                break
            wk.pop()
            w, b = wk.occupied_co[chess.WHITE], wk.occupied_co[chess.BLACK]
            add(self._delta(LL, cur, cw, cb, w, b) - pen * k, "moves", k, [], None, w, b)
            if k == 1:
                for mv in list(wk.legal_moves):
                    wk.push(mv)
                    w2, b2 = wk.occupied_co[chess.WHITE], wk.occupied_co[chess.BLACK]
                    add(self._delta(LL, cur, cw, cb, w2, b2) - 2 * pen, "moves", 1, [mv], None, w2, b2)
                    wk.pop()
        # Neue Partie (Grundstellung), ggf. in beiden Ausrichtungen
        init = chess.Board()
        iw, ib = init.occupied_co[chess.WHITE], init.occupied_co[chess.BLACK]
        s_cur = float(LL[np.arange(64), cur].sum())
        for fl in ((self.flipped, not self.flipped) if fixed_orientation is None else (fixed_orientation,)):
            LLf = LL if fl == self.flipped else self._ll(obs, fl)
            s_init = float(LLf[np.arange(64), self._state(init)].sum())
            add(s_init - s_cur - self.NEWGAME_PENALTY, "newgame", 0, [], fl, iw, ib)

        cands.sort(key=lambda c: -c[0])
        best = cands[0]
        second = next((c for c in cands[1:] if c[5] != best[5] or c[4] != best[4]), None)
        margin = best[0] - (second[0] if second else -99.0)
        if best[0] >= self.TAU_GAIN and margin >= self.TAU_MARGIN:
            return Decision(best[1], best[2], best[3], best[0], margin, mismatch, best[4])
        return Decision("unclear", gain=best[0], margin=margin, mismatch=mismatch)

    def apply(self, dec, obs):
        """Wendet eine Entscheidung an. Gibt die gespielten Züge (SAN) zurück."""
        if dec.kind == "newgame":
            self.start_new(dec.flipped)
            return []
        sans = []
        for _ in range(dec.undo):
            self.board.pop()
        for mv in dec.moves:
            if mv.promotion:
                mv = self._pick_promotion(mv, obs)
            if mv != chess.Move.null():
                sans.append(self.board.san(mv))
            self.board.push(mv)
        self.turn_uncertain = False
        return sans

    def _pick_promotion(self, mv, obs):
        color = self.board.turn
        cell = _SQ_TO_CELL[self.flipped][mv.to_square]
        best, best_s = chess.QUEEN, -9.0
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            sym = chess.Piece(pt, color).symbol()
            s = float(obs.scores[cell, SYM_IDX[sym]])
            if s > best_s + (0.08 if best != chess.QUEEN else 0.0):
                best, best_s = pt, s
        return chess.Move(mv.from_square, mv.to_square, promotion=best)


# ====================================================================== Sitzung (Zustandsautomat pro Scan)
class Session:
    CONFIRM = 2          # gleiche Entscheidung in so vielen aufeinanderfolgenden Frames
    LOST_AFTER = 4       # so viele unklare Frames mit deutlicher Abweichung -> neu synchronisieren

    def __init__(self, vision):
        self.vision = vision
        self.tracker = GameTracker()
        self._pend_key, self._pend_n = None, 0
        self._lost_n = 0
        self._sync_key, self._sync_n = None, 0

    def reset(self):
        self.tracker = GameTracker()
        self._pend_key, self._pend_n = None, 0
        self._lost_n = 0
        self._sync_key, self._sync_n = None, 0

    def start_new(self, flipped):
        self.reset()
        self.tracker.start_new(flipped)

    def _try_sync(self, obs, orientation_mode, hint_flipped):
        """Freie Erkennung ohne Vorwissen. Gibt (board, flipped, certain_turn) oder None."""
        if orientation_mode == "white":
            options = [False]
        elif orientation_mode == "black":
            options = [True]
        else:
            options = [hint_flipped, not hint_flipped]
        best = None
        for fl in options:
            pos = free_position(obs, fl)
            my_color = chess.BLACK if fl else chess.WHITE
            bd, certain = position_to_board(pos, my_color)
            if bd is None:
                continue
            score = 3.0 + 0.05 * orientation_score(pos)
            if fl != options[0]:
                score -= 0.5
            if best is None or score > best[0]:
                best = (score, bd, fl, certain)
        if best is None:
            return None
        return best[1], best[2], best[3]

    def step(self, obs, orientation_mode="auto"):
        """Verarbeitet eine Beobachtung. Gibt dict(kind=..., ...) zurück."""
        tr = self.tracker
        if not tr.synced:
            return self._sync_step(obs, orientation_mode, False)
        fixed = None if orientation_mode == "auto" else (orientation_mode == "black")
        dec = tr.infer(obs, fixed_orientation=fixed)
        if dec.kind == "same":
            self._pend_key, self._pend_n = None, 0
            self._lost_n = 0
            return dict(kind="same")
        if dec.kind in ("moves", "newgame"):
            self._lost_n = 0
            if dec.key == self._pend_key:
                self._pend_n += 1
            else:
                self._pend_key, self._pend_n = dec.key, 1
            if self._pend_n >= self.CONFIRM:
                self._pend_key, self._pend_n = None, 0
                sans = tr.apply(dec, obs)
                return dict(kind="newgame" if dec.kind == "newgame" else "moved", sans=sans, decision=dec)
            return dict(kind="pending", decision=dec)
        # unklar
        self._pend_key, self._pend_n = None, 0
        if dec.mismatch >= 3:
            self._lost_n += 1
            if self._lost_n >= self.LOST_AFTER:
                return self._sync_step(obs, orientation_mode, True)
            return dict(kind="unclear", decision=dec)
        self._lost_n = 0
        return dict(kind="same", soft=True)        # 1-2 abweichende Felder: Pfeil/Hinweis/Rauschen, Stand bleibt

    def _sync_step(self, obs, orientation_mode, was_lost):
        res = self._try_sync(obs, orientation_mode, self.tracker.flipped)
        if res is None:
            return dict(kind="unsynced")
        bd, fl, certain = res
        key = (bd.board_fen(), fl)
        if key == self._sync_key:
            self._sync_n += 1
        else:
            self._sync_key, self._sync_n = key, 1
        if self._sync_n >= self.CONFIRM:
            self._sync_key, self._sync_n = None, 0
            self._lost_n = 0
            self.tracker.set_board(bd, fl, turn_uncertain=True)
            return dict(kind="resynced", sans=[])
        return dict(kind="syncing")


# ====================================================================== Brettbereich auf das Raster einrasten
def _fit_axis(profile, guess_origin, guess_size):
    """Sucht (Ursprung, Feldbreite) so, dass 7 innere Rasterlinien auf Peaks des Profils liegen."""
    prof = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (0, 0), 1.0).ravel()
    idx = np.arange(len(prof), dtype=np.float32)
    pg = guess_size / 8.0

    def score(o, p):
        pos = o[..., None] + p[..., None] * np.arange(0, 9, dtype=np.float32) - 1.0
        vals = np.interp(pos, idx, prof, left=0.0, right=0.0)
        cap = np.median(vals[..., 1:8], axis=-1, keepdims=True)
        vc_ = np.minimum(vals, cap)
        total = vc_[..., 1:8].sum(axis=-1) + vc_[..., [0, 8]].sum(axis=-1)
        return total - 1.0 * (np.abs(o - guess_origin) / pg) * cap[..., 0]

    best = None
    for (o_lo, o_hi, o_step, p_lo, p_hi, p_step) in (
            (guess_origin - 0.16 * guess_size, guess_origin + 0.16 * guess_size, 0.5, 0.88 * pg, 1.12 * pg, 0.25),):
        os_ = np.arange(o_lo, o_hi, o_step, dtype=np.float32)
        ps = np.arange(p_lo, p_hi, p_step, dtype=np.float32)
        O, P = np.meshgrid(os_, ps, indexing="ij")
        S = score(O, P)
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        best = (float(O[i, j]), float(P[i, j]))
    o, p = best
    os_ = np.arange(o - 1.0, o + 1.0, 0.05, dtype=np.float32)
    ps = np.arange(p - 0.3, p + 0.3, 0.02, dtype=np.float32)
    O, P = np.meshgrid(os_, ps, indexing="ij")
    S = score(O, P)
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    o, p = float(O[i, j]), float(P[i, j])
    lines = np.interp(o + p * np.arange(1, 8) - 1.0, idx, prof, left=0.0, right=0.0)
    quality = float(np.median(lines) / (np.percentile(prof, 80) + 2.0))
    return o, p, float(np.mean(lines)), quality


def refine_board_rect(screen, rect):
    """screen: BGR-Screenshot, rect=(x,y,w,h) grob vom Nutzer gezogen.
    Gibt (x, y, size, info) auf das 8x8-Raster eingerastet zurück oder None, wenn kein Raster gefunden wurde."""
    x, y, w, h = [int(v) for v in rect]
    n = min(w, h)
    m = int(0.16 * n)
    H, W = screen.shape[:2]
    X0, Y0 = max(0, x - m), max(0, y - m)
    X1, Y1 = min(W, x + n + m), min(H, y + n + m)
    if X1 - X0 < 100 or Y1 - Y0 < 100:
        return None
    reg = cv2.cvtColor(np.ascontiguousarray(screen[Y0:Y1, X0:X1, :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    reg = cv2.GaussianBlur(reg, (0, 0), 0.7)
    gx = np.abs(np.diff(reg, axis=1))
    gy = np.abs(np.diff(reg, axis=0))
    lx, ly = x - X0, y - Y0
    r0, r1 = int(ly + 0.12 * n), int(ly + 0.88 * n)
    c0, c1 = int(lx + 0.12 * n), int(lx + 0.88 * n)
    colprof = np.median(gx[max(0, r0):max(1, r1), :], axis=0)
    rowprof = np.median(gy[:, max(0, c0):max(1, c1)], axis=1)
    ox, px, mx, qx = _fit_axis(colprof, lx, n)
    oy, py, my, qy = _fit_axis(rowprof, ly, n)
    if min(mx, my) < 5.0 or min(qx, qy) < 2.5 or abs(px - py) > 0.02 * max(px, py):
        return None
    p = 0.5 * (px + py)
    info = dict(dx=X0 + ox - x, dy=Y0 + oy - y, dsize=8 * p - n, quality=min(qx, qy))
    return int(round(X0 + ox)), int(round(Y0 + oy)), int(round(8 * p)), info



# ====================================================================== Spielstärke
ELO_PRESETS = [
    "800 (Anfänger – sehr leicht)",
    "1100 (Leicht)",
    "1320 (Stockfish Min-Elo)",
    "1500 (Mittel)",
    "1700 (Fortgeschritten)",
    "1900 (Stark)",
    "2100 (Sehr stark)",
    "2400 (Meister-Niveau)",
    "Max (Volle Stärke)",
]


def elo_params(txt):
    """-> (UCI_LimitStrength, UCI_Elo, depth, time)"""
    if txt.startswith("Max"):
        return (False, None, 18, 8.0)
    try:
        elo = int(txt.split()[0])
    except Exception:
        return (True, 1500, None, 0.25)
    if elo < 1320:
        return (True, 1320, 1 if elo <= 900 else 2, 0.08)
    if elo <= 1500:
        return (True, elo, 6, 0.15)
    if elo <= 1900:
        return (True, elo, 10, 0.25)
    if elo <= 2200:
        return (True, elo, 13, 0.35)
    return (True, min(3190, elo), 16, 0.50)


def _read_image(path):
    """Bild lesen (auch mit Umlauten im Pfad, auch .webp)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass
    try:
        return cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


# ====================================================================== Anwendung
class Analyzer:
    def __init__(self, root):
        self.root = root
        root.title("Chess AI Analyzer")
        root.geometry("1040x900")
        root.minsize(880, 780)

        self.running = False
        self.engine = None
        self.board_rect = None
        self.vision = BoardVision()
        self.session = Session(self.vision)
        self.ui_q = queue.Queue()
        self.settings = {}
        self.state_lock = threading.Lock()       # schützt vision/session (kurze Abschnitte)
        self.engine_lock = threading.Lock()
        self.scan_busy = threading.Lock()        # nur ein Scan gleichzeitig
        self._tls = threading.local()
        self.need_analysis = True
        self.analyzed_key = None
        self.last_best_move = None
        self.consecutive_errors = 0
        self._engine_cfg_key = None

        self.engine_path = tk.StringVar()
        self.orientation_mode = tk.StringVar(value="auto")
        self.detected_side = tk.StringVar(value="unbekannt")
        self.status = tk.StringVar(value="Brettbereich auswählen und im Startbild '2. Aktuelles Brett als Muster lernen' klicken.")
        self.eval_text = tk.StringVar(value="Noch keine Stellung erkannt")
        self.best_text = tk.StringVar(value="—")
        self.best_move_label = tk.StringVar(value="Bester Zug für deine Seite: —")
        self.turn_text = tk.StringVar(value="")
        self.fen = tk.StringVar(value="—")
        self.elo_mode = tk.StringVar(value="1500 (Mittel)")
        self.interval = tk.DoubleVar(value=1.0)
        self.wait_opponent_move = tk.BooleanVar(value=True)
        self.monitor_idx = tk.IntVar(value=1)

        self._load_config()
        self._ui()
        self._snapshot_settings()
        self._draw_board(None, False, None)
        if not self.vision.ready:
            self.status.set("Bitte Brettbereich wählen und im Startbild '2. Aktuelles Brett als Muster lernen' klicken.")
        elif self.board_rect:
            self.status.set("Muster geladen. Brett ist vermutlich noch in Grundstellung? Sonst 'START' – die Stellung wird dann neu eingelesen.")
            self.session.reset()
        self._poll_ui()

    # ------------------------------------------------------------------ UI
    def _ui(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="CHESS AI ANALYZER", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Live-Analyse für deine (untere) Seite | Partieverfolgung mit legalen Zügen | Elo-Einstellung",
            foreground="#666",
        ).pack(anchor="w", pady=(0, 10))

        row = ttk.Frame(outer)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="1. Brettbereich auswählen", command=self.select_board).pack(side="left")
        ttk.Button(row, text="2. Aktuelles Brett als Muster lernen", command=self.learn_current_board).pack(side="left", padx=8)
        ttk.Button(row, text="Referenz (Fallback)", command=self.calibrate_reference).pack(side="left")
        ttk.Button(row, text="Stockfish auswählen", command=self.choose_engine).pack(side="left", padx=8)

        er = ttk.Frame(outer)
        er.pack(fill="x", pady=5)
        ttk.Label(er, text="Stockfish:").pack(side="left")
        ttk.Entry(er, textvariable=self.engine_path).pack(side="left", fill="x", expand=True, padx=6)

        opts = ttk.Frame(outer)
        opts.pack(fill="x", pady=6)
        ttk.Label(opts, text="Spielstärke (Elo):").pack(side="left")
        elo_cb = ttk.Combobox(opts, textvariable=self.elo_mode, values=ELO_PRESETS, state="readonly", width=26)
        elo_cb.pack(side="left", padx=(5, 14))
        elo_cb.bind("<<ComboboxSelected>>", lambda e: self._on_elo_change())

        ttk.Label(opts, text="Intervall (s):").pack(side="left", padx=(0, 4))
        ttk.Spinbox(opts, from_=0.5, to=10, increment=0.5, width=5, textvariable=self.interval, command=self._save).pack(side="left")

        ttk.Label(opts, text="Brettlage:").pack(side="left", padx=(14, 4))
        ob = ttk.Combobox(opts, textvariable=self.orientation_mode, values=["auto", "white", "black"], state="readonly", width=8)
        ob.pack(side="left")
        ob.bind("<<ComboboxSelected>>", lambda e: self._save())

        ttk.Label(opts, text="Monitor:").pack(side="left", padx=(14, 4))
        ttk.Spinbox(opts, from_=1, to=8, width=3, textvariable=self.monitor_idx, command=self._save).pack(side="left")

        ttk.Label(opts, text="Deine Seite (unten):").pack(side="left", padx=(12, 3))
        ttk.Label(opts, textvariable=self.detected_side, font=("Segoe UI", 9, "bold")).pack(side="left")

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=8)
        ttk.Button(controls, text="▶ START LIVE SCAN", command=self.start).pack(side="left")
        ttk.Button(controls, text="■ STOP", command=self.stop).pack(side="left", padx=8)
        ttk.Button(controls, text="Jetzt scannen", command=self.scan_once).pack(side="left")
        ttk.Button(controls, text="Stellung neu einlesen", command=self.reset_round).pack(side="left", padx=8)
        ttk.Button(controls, text="Debug speichern", command=self.save_debug).pack(side="left")
        ttk.Checkbutton(
            controls,
            text="Nur analysieren, wenn ich am Zug bin",
            variable=self.wait_opponent_move,
            command=self._on_wait_change,
        ).pack(side="left", padx=(14, 0))

        ttk.Separator(outer).pack(fill="x", pady=10)

        main = ttk.Frame(outer)
        main.pack(fill="both", expand=True)

        board_frame = ttk.Frame(main)
        board_frame.pack(side="left", padx=(0, 16), anchor="n")
        self.board_size = 384
        self.board_canvas = tk.Canvas(
            board_frame, width=self.board_size, height=self.board_size,
            bg="#222", highlightthickness=1, highlightbackground="#444",
        )
        self.board_canvas.pack()
        ttk.Label(board_frame, textvariable=self.turn_text, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 0))

        info_frame = ttk.Frame(main)
        info_frame.pack(side="left", fill="both", expand=True)

        ttk.Label(info_frame, text="Stellungsbewertung (deine Sicht)", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.bar = tk.Canvas(info_frame, height=28, bg="#222", highlightthickness=0)
        self.bar.pack(fill="x", pady=5)
        self.bar.bind("<Configure>", lambda e: self.draw_bar(self._bar_adv, self._bar_white))
        self._bar_adv, self._bar_white = 0.0, True

        ttk.Label(info_frame, textvariable=self.eval_text, font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(6, 4))
        ttk.Label(info_frame, textvariable=self.best_move_label, font=("Segoe UI", 13, "bold"), foreground="#176b38").pack(anchor="w", pady=(6, 4))
        ttk.Label(info_frame, text="Beste Fortsetzung", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        ttk.Label(info_frame, textvariable=self.best_text, font=("Consolas", 11), wraplength=490).pack(anchor="w", pady=4)
        ttk.Label(info_frame, text="Erkannte Stellung (FEN)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 0))
        ttk.Entry(info_frame, textvariable=self.fen, state="readonly").pack(fill="x", pady=4)
        ttk.Label(info_frame, textvariable=self.status, foreground="#176b38", wraplength=490).pack(anchor="w", pady=(12, 0))

    # ------------------------------------------------------------------ Thread-sichere UI-Hilfen
    def ui(self, fn):
        self.ui_q.put(fn)

    def say(self, text):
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
        self.root.after(80, self._poll_ui)

    def _snapshot_settings(self):
        s = dict(self.settings) if self.settings else dict(
            interval=1.0, orientation="auto", elo="1500 (Mittel)", wait=True, engine_path="", monitor=1)
        for key, var, conv in (("interval", self.interval, float), ("orientation", self.orientation_mode, str),
                               ("elo", self.elo_mode, str), ("wait", self.wait_opponent_move, bool),
                               ("engine_path", self.engine_path, str), ("monitor", self.monitor_idx, int)):
            try:
                s[key] = conv(var.get())
            except Exception:
                pass
        s["interval"] = max(0.4, s["interval"])
        s["monitor"] = max(1, s["monitor"])
        self.settings = s

    # ------------------------------------------------------------------ Einstellungen
    def _on_elo_change(self):
        self._save()
        self.need_analysis = True
        self.status.set(f"Elo geändert auf: {self.elo_mode.get()}")

    def _on_wait_change(self):
        self._save()
        self.need_analysis = True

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
                self.interval.set(float(d.get("interval", 1.0)))
                if d.get("orientation_mode") in ("auto", "white", "black"):
                    self.orientation_mode.set(d["orientation_mode"])
                self.monitor_idx.set(int(d.get("monitor", 1)))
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
        d = {
            "board_rect": self.board_rect,
            "engine_path": self.engine_path.get(),
            "elo_mode": self.elo_mode.get(),
            "wait_opponent_move": bool(self.wait_opponent_move.get()),
            "interval": self._safe_get(self.interval, 1.0),
            "orientation_mode": self.orientation_mode.get(),
            "monitor": self._safe_get(self.monitor_idx, 1),
        }
        try:
            with open(CONFIG, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
        except Exception:
            traceback.print_exc()

    @staticmethod
    def _safe_get(var, default):
        try:
            return var.get()
        except Exception:
            return default

    def _save_templates(self):
        try:
            np.savez_compressed(TEMPLATES, **self.vision.to_arrays())
        except Exception:
            traceback.print_exc()

    def choose_engine(self):
        p = filedialog.askopenfilename(
            title="Stockfish auswählen",
            filetypes=[("Windows Programme", "*.exe"), ("Alle Dateien", "*.*")],
        )
        if p:
            self.engine_path.set(p)
            self._save()
            self._close_engine()
            self.need_analysis = True

    # ------------------------------------------------------------------ Bildschirm
    def _sct(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            sct = (getattr(mss, "MSS", None) or mss.mss)()
            self._tls.sct = sct
        return sct

    def _grab_screen(self):
        for attempt in (0, 1):
            try:
                sct = self._sct()
                mons = sct.monitors
                idx = min(max(1, int(self.settings.get("monitor", 1))), len(mons) - 1)
                shot = np.array(sct.grab(mons[idx]))
                return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
            except Exception:
                self._tls.sct = None
                if attempt:
                    raise

    def _crop_normalize(self, screen):
        if not self.board_rect:
            raise RuntimeError("Bitte zuerst den Brettbereich auswählen.")
        x, y, w, h = self.board_rect
        H, W = screen.shape[:2]
        n = min(w, h)
        x, y = max(0, x), max(0, y)
        crop = screen[y: min(H, y + n), x: min(W, x + n)]
        if crop.size == 0 or min(crop.shape[:2]) < 100:
            raise RuntimeError("Ausgewählter Brettbereich liegt außerhalb des Bildschirms (Monitor prüfen).")
        return cv2.resize(crop, (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)

    def capture(self):
        return self._crop_normalize(self._grab_screen())

    def select_board(self):
        self._snapshot_settings()
        self.root.iconify()
        self.root.update()
        time.sleep(0.4)
        try:
            sct = self._sct()
            mons = sct.monitors
            idx = min(max(1, self.settings["monitor"]), len(mons) - 1)
            mon = mons[idx]
            shot = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        except Exception as e:
            self.root.deiconify()
            messagebox.showerror("Screenshot", f"Bildschirm konnte nicht gelesen werden:\n{e}")
            return
        h, w = shot.shape[:2]
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry(f"{w}x{h}+{mon['left']}+{mon['top']}")
        win.update_idletasks()
        win.update()
        cw, ch = max(1, win.winfo_width()), max(1, win.winfo_height())
        sx, sy = w / cw, h / ch              # Korrektur bei Skalierung (DPI)
        im = Image.fromarray(cv2.cvtColor(shot, cv2.COLOR_BGR2RGB))
        if (cw, ch) != (w, h):
            im = im.resize((cw, ch), Image.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        c = tk.Canvas(win, width=cw, height=ch, highlightthickness=0, cursor="crosshair")
        c.pack(fill="both", expand=True)
        c.create_image(0, 0, image=photo, anchor="nw")
        c.image = photo
        c.create_rectangle(0, 0, cw, 55, fill="#111", outline="")
        c.create_text(
            15, 15, anchor="nw", fill="white", font=("Segoe UI", 16, "bold"),
            text="Ziehe ein Rechteck grob um die 8×8 Felder (der Rand rastet automatisch auf das Raster ein). ESC = Abbrechen",
        )
        win.focus_force()
        state = {"p": None, "id": None}

        def close():
            try:
                win.destroy()
            finally:
                self.root.deiconify()

        def down(e):
            state["p"] = (e.x, e.y)
            state["id"] = c.create_rectangle(e.x, e.y, e.x, e.y, outline="#00ff55", width=3)

        def move(e):
            if state["p"] and state["id"]:
                c.coords(state["id"], *state["p"], e.x, e.y)

        def up(e):
            if not state["p"]:
                return
            x1, y1 = state["p"]
            x2, y2 = e.x, e.y
            x, y = int(min(x1, x2) * sx), int(min(y1, y2) * sy)
            ww, hh = int(abs(x2 - x1) * sx), int(abs(y2 - y1) * sy)
            if ww > 180 and hh > 180 and 0.8 < ww / hh < 1.25:
                msg = ""
                n = min(ww, hh)
                rect = [x, y, n, n]
                try:
                    r = refine_board_rect(shot, (x, y, ww, hh))
                except Exception:
                    r = None
                if r is not None:
                    rect = [r[0], r[1], r[2], r[2]]
                    msg = f" (auf Raster eingerastet: {r[3]['dx']:+.0f}/{r[3]['dy']:+.0f} px, Größe {r[3]['dsize']:+.0f} px)"
                else:
                    msg = " (Raster nicht erkannt – Auswahl unverändert übernommen)"
                self.board_rect = rect
                self.status.set(f"Brettbereich gespeichert: {rect[2]}×{rect[3]} px{msg}")
                self._save()
                self.session.reset()
                close()
            else:
                state["p"] = None
                if state["id"]:
                    c.delete(state["id"])
                messagebox.showwarning("Auswahl", "Bitte ein (annähernd) quadratisches Rechteck um die 64 Felder ziehen.")

        c.bind("<Button-1>", down)
        c.bind("<B1-Motion>", move)
        c.bind("<ButtonRelease-1>", up)
        win.bind("<Escape>", lambda e: close())
        c.bind("<Button-3>", lambda e: close())

    def _refine_current_rect(self, screen):
        """Rastet den gespeicherten Bereich anhand eines frischen Screenshots erneut ein."""
        if not self.board_rect:
            return
        x, y, w, h = self.board_rect
        try:
            r = refine_board_rect(screen, (x, y, w, h))
        except Exception:
            r = None
        if r is not None and max(abs(r[0] - x), abs(r[1] - y), abs(r[2] - w)) <= max(40, int(0.1 * w)):
            self.board_rect = [r[0], r[1], r[2], r[2]]
            self._save()

    # ------------------------------------------------------------------ Lernen
    def _after_learn(self, flipped, info, label):
        with self.state_lock:
            self.session.start_new(flipped)
        self.need_analysis = True
        self.analyzed_key = None
        self.last_best_move = None
        side = "Schwarz unten" if flipped else "Weiß unten"
        self.detected_side.set(side)
        changed = ""
        if self.orientation_mode.get() != "auto":
            self.orientation_mode.set("auto")
            changed = " Brettlage wurde auf 'auto' gestellt."
        self._save_templates()
        self._save()
        self._show_tracker_board()
        ok_p, ok_e = info["pieces_ok"], info["empty_ok"]
        self.status.set(f"{label} gelernt ({side}). Selbsttest: Figuren {ok_p}/32, leere Felder {ok_e}/32.{changed}")
        if ok_p < 32 or ok_e < 32:
            messagebox.showwarning(
                "Gelernt – mit Vorbehalt",
                f"Selbsttest: Figuren {ok_p}/32, leere Felder {ok_e}/32.\n\n"
                "Das Brett sollte in der Grundstellung stehen, ohne Pfeile, Markierungen oder Zughinweise "
                "(Punkte/Ringe) und ohne verdeckende Fenster. Bitte erneut lernen.")
        else:
            messagebox.showinfo("Gelernt", f"Muster inkl. Farbkalibrierung gespeichert ({side}).")

    def calibrate_reference(self):
        if not os.path.exists(REFERENCE):
            messagebox.showerror("Referenz fehlt", "reference_board.webp fehlt im Programmordner.")
            return
        ref = _read_image(REFERENCE)
        if ref is None:
            messagebox.showerror("Referenz fehlerhaft", "reference_board.webp konnte nicht geladen werden.")
            return
        rh, rw = ref.shape[:2]
        ref = ref[6: min(rh, 1001), 8: min(rw, 1005)]
        ref = cv2.resize(ref, (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)
        try:
            with self.state_lock:
                flipped, info = self.vision.learn(ref)
        except Exception as e:
            messagebox.showerror("Kalibrierung", str(e))
            return
        self._after_learn(flipped, info, "Referenzmuster")

    def learn_current_board(self):
        try:
            self._snapshot_settings()
            screen = self._grab_screen()
            self._refine_current_rect(screen)
            img = self._crop_normalize(screen)
            with self.state_lock:
                flipped, info = self.vision.learn(img)
        except Exception as e:
            messagebox.showerror("Fehler", str(e))
            return
        self._after_learn(flipped, info, "Aktuelles Startbrett")

    # ------------------------------------------------------------------ Steuerung
    def reset_round(self):
        with self.state_lock:
            self.session.reset()
        self.need_analysis = True
        self.analyzed_key = None
        self.last_best_move = None
        self.status.set("Stellung wird beim nächsten Scan neu eingelesen (Annahme: du bist am Zug).")

    def start(self):
        if self.running:
            return
        if not self.vision.ready:
            messagebox.showinfo("Muster fehlen", "Bitte zuerst '2. Aktuelles Brett als Muster lernen' (oder Referenz) nutzen.")
            return
        self.running = True
        self.status.set("Live-Scan läuft …")
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        self.status.set("Live-Scan gestoppt.")

    def scan_once(self):
        self.need_analysis = True
        self.analyzed_key = None
        threading.Thread(target=self._scan_guarded, daemon=True).start()

    def _loop(self):
        while self.running:
            t0 = time.time()
            self._scan_guarded()
            wait = max(0.3, float(self.settings.get("interval", 1.0)) - (time.time() - t0))
            end = time.time() + wait
            while self.running and time.time() < end:
                time.sleep(0.05)

    def _scan_guarded(self):
        if not self.scan_busy.acquire(blocking=False):
            return
        try:
            self._scan_step()
            self.consecutive_errors = 0
        except Exception as e:
            self.consecutive_errors += 1
            msg = str(e) or e.__class__.__name__
            if not isinstance(e, RuntimeError):
                traceback.print_exc()
            self.say(f"Fehler: {msg}" if self.consecutive_errors > 2 or "Stockfish" in msg or "Bereich" in msg
                     else f"Übersprungen ({self.consecutive_errors}): {msg}")
        finally:
            self.scan_busy.release()

    # ------------------------------------------------------------------ Ein Scan
    def _observe_and_step(self):
        img = self.capture()
        with self.state_lock:
            obs = self.vision.observe(img)
            res = self.session.step(obs, self.settings.get("orientation", "auto"))
        return res

    def _scan_step(self):
        if not self.vision.ready:
            raise RuntimeError("Noch keine Muster gelernt.")
        res = self._observe_and_step()
        tries = 0
        while res["kind"] in ("pending", "syncing") and tries < 3:      # schnelle Bestätigung
            time.sleep(0.3)
            res = self._observe_and_step()
            tries += 1
        kind = res["kind"]
        tracker = self.session.tracker

        if kind in ("moved", "newgame", "resynced"):
            self.need_analysis = True
            self.last_best_move = None
            if kind == "moved" and res.get("sans"):
                who = "Du" if self._last_mover_is_me(tracker, len(res["sans"])) else "Gegner"
                self.say(f"{who}: {' '.join(res['sans'])}")
            elif kind == "newgame":
                self.say("Neue Partie erkannt – Grundstellung.")
            elif kind == "resynced":
                self.say("Stellung neu eingelesen.")
            self._show_tracker_board()
        elif kind == "pending":
            self.say("Änderung erkannt – warte auf stabilen Frame …")
        elif kind == "syncing":
            self.say("Stellung wird eingelesen – warte auf stabilen Frame …")
        elif kind == "unsynced":
            self.say("Stellung nicht erkennbar (ungültig) – ist das Brett vollständig sichtbar?")
        elif kind == "unclear":
            d = res.get("decision")
            self.say(f"Stellung unklar ({d.mismatch if d else '?'} Felder weichen ab) – warte auf stabiles Bild …")

        if not tracker.synced:
            return
        board = tracker.board
        my_color = chess.BLACK if tracker.flipped else chess.WHITE
        self._update_turn_label(board, my_color)
        if board.is_game_over():
            if self.need_analysis:
                self.need_analysis = False
                self._show_game_over(board)
            return
        wait_mode = bool(self.settings.get("wait", True))
        if wait_mode and board.turn != my_color:
            if self.need_analysis:
                self.need_analysis = False
                self.last_best_move = None
                self._show_tracker_board()
                self.ui(lambda: self.best_move_label.set("Bester Zug für dich: — (Gegner ist am Zug)"))
                if kind not in ("moved",):
                    self.say("Warte auf Gegnerzug …")
            return
        key = (board.fen(), self.settings.get("elo"), my_color)
        if self.need_analysis or key != self.analyzed_key:
            self.say("Berechne Zug …")
            self._analyze(board.copy(), tracker.flipped, my_color, key)

    @staticmethod
    def _last_mover_is_me(tracker, n_plies):
        """War der zuletzt erkannte Zug von mir? (Nach dem Zug ist die Gegenseite dran.)"""
        my_color = chess.BLACK if tracker.flipped else chess.WHITE
        last_mover = not tracker.board.turn
        return last_mover == my_color

    # ------------------------------------------------------------------ Anzeige
    def _show_tracker_board(self):
        tr = self.session.tracker
        if tr.synced:
            b, fl = tr.board.copy(), tr.flipped
            bm = self.last_best_move
            self.ui(lambda: (self._draw_board(b, fl, bm), self.fen.set(b.fen()),
                             self.detected_side.set("Schwarz unten" if fl else "Weiß unten")))

    def _update_turn_label(self, board, my_color):
        t = "Weiß" if board.turn == chess.WHITE else "Schwarz"
        who = "du" if board.turn == my_color else "Gegner"
        txt = f"Am Zug: {t} ({who})"
        self.ui(lambda s=txt: self.turn_text.set(s))

    def _show_game_over(self, board):
        res = board.result(claim_draw=False)
        if board.is_checkmate():
            txt = "Schachmatt – " + ("Schwarz" if board.turn == chess.WHITE else "Weiß") + " gewinnt"
        elif board.is_stalemate():
            txt = "Patt"
        else:
            txt = f"Partie beendet ({res})"
        self.last_best_move = None
        b, fl = board.copy(), self.session.tracker.flipped
        self.ui(lambda: (self._draw_board(b, fl, None), self.best_move_label.set(txt), self.best_text.set("—")))

    def _draw_board(self, board, flipped, best_move):
        c = self.board_canvas
        c.delete("all")
        sq = self.board_size // 8
        light, dark = "#f0d9b5", "#b58863"
        hl_from, hl_to = "#cdd26a", "#aaa23a"
        from_rc = to_rc = None
        if best_move is not None:
            from_rc = sq_to_img(best_move.from_square, flipped)
            to_rc = sq_to_img(best_move.to_square, flipped)
        for r in range(8):
            for col in range(8):
                x0, y0 = col * sq, r * sq
                color = light if (r + col) % 2 == 0 else dark
                if (r, col) == from_rc:
                    color = hl_from
                elif (r, col) == to_rc:
                    color = hl_to
                c.create_rectangle(x0, y0, x0 + sq, y0 + sq, fill=color, outline="")
                if board is None:
                    continue
                piece = board.piece_at(img_to_sq(r, col, flipped))
                if piece:
                    sym = piece.symbol()
                    glyph = UNICODE_PIECES.get(sym, sym)
                    fg = "#ffffff" if sym.isupper() else "#111111"
                    oc = "#111111" if sym.isupper() else "#eeeeee"
                    font = ("Segoe UI Symbol", int(sq * 0.68))
                    c.create_text(x0 + sq / 2 + 1, y0 + sq / 2 + 1, text=glyph, font=font, fill=oc)
                    c.create_text(x0 + sq / 2, y0 + sq / 2, text=glyph, font=font, fill=fg)
        if from_rc and to_rc:
            fx, fy = from_rc[1] * sq + sq / 2, from_rc[0] * sq + sq / 2
            tx, ty = to_rc[1] * sq + sq / 2, to_rc[0] * sq + sq / 2
            c.create_line(fx, fy, tx, ty, arrow=tk.LAST, arrowshape=(14, 16, 6), width=6,
                          fill="#1f9d55", capstyle=tk.ROUND)

    def draw_bar(self, adv, side_is_white=True):
        self._bar_adv, self._bar_white = adv, side_is_white
        self.bar.delete("all")
        w = max(1, self.bar.winfo_width())
        h = max(1, self.bar.winfo_height())
        split = int(w * (0.5 + max(-1, min(1, adv)) / 2))
        self.bar.create_rectangle(0, 0, split, h, fill="#1f9d55", outline="")
        self.bar.create_rectangle(split, 0, w, h, fill="#333", outline="")
        self.bar.create_text(8, h / 2, anchor="w", text="DU (WEISS)" if side_is_white else "DU (SCHWARZ)", fill="#fff")
        self.bar.create_text(w - 8, h / 2, anchor="e", text="GEGNER", fill="#fff")

    # ------------------------------------------------------------------ Engine
    def _close_engine(self):
        with self.engine_lock:
            try:
                if self.engine:
                    self.engine.quit()
            except Exception:
                pass
            self.engine = None
            self._engine_cfg_key = None

    def _ensure_engine(self):
        if self.engine is not None:
            return
        path = self.settings.get("engine_path", "")
        if not path or not os.path.isfile(path):
            raise RuntimeError("Stockfish fehlt. Bitte stockfish.exe auswählen.")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.engine = chess.engine.SimpleEngine.popen_uci(path, **kw)
        self._engine_cfg_key = None
        try:
            opts = {}
            if "Threads" in self.engine.options:
                opts["Threads"] = max(1, min(4, (os.cpu_count() or 2) - 1))
            if "Hash" in self.engine.options:
                opts["Hash"] = 128
            if opts:
                self.engine.configure(opts)
        except Exception:
            pass

    def _configure_strength(self, use_limit, uci_elo):
        key = (use_limit, uci_elo)
        if key == self._engine_cfg_key:
            return
        try:
            if use_limit and uci_elo is not None:
                opt = self.engine.options.get("UCI_Elo")
                elo = int(uci_elo)
                if opt is not None and opt.min is not None and opt.max is not None:
                    elo = max(int(opt.min), min(int(opt.max), elo))
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            else:
                self.engine.configure({"UCI_LimitStrength": False})
            self._engine_cfg_key = key
        except Exception:
            traceback.print_exc()

    def _analyze(self, board, flipped, my_color, key):
        use_limit, uci_elo, depth, tlim = elo_params(self.settings.get("elo", "1500 (Mittel)"))
        with self.engine_lock:
            self._ensure_engine()
            self._configure_strength(use_limit, uci_elo)
            kw = {}
            if depth is not None:
                kw["depth"] = depth
            if tlim is not None:
                kw["time"] = tlim
            try:
                with self.engine.analysis(board, chess.engine.Limit(**kw), info=chess.engine.INFO_ALL) as an:
                    best = an.wait()
                    info = dict(an.info)
            except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
                self.engine = None
                self._engine_cfg_key = None
                raise RuntimeError("Stockfish wurde beendet – wird beim nächsten Scan neu gestartet.")
        pv = list(info.get("pv") or [])
        move = best.move if best and best.move else (pv[0] if pv else None)
        score = info.get("score")
        if score is not None:
            s = score.pov(my_color)
            if s.is_mate():
                m = s.mate()
                val = f"Matt in {m}" if m and m > 0 else f"Matt gegen dich in {abs(m or 0)}"
                bar = 1.0 if (m and m > 0) else -1.0
            else:
                cp = s.score(mate_score=10000) or 0
                val = f"{cp / 100.0:+.2f}"
                bar = max(-1.0, min(1.0, cp / 800.0))
        else:
            val, bar = "?", 0.0
        # Fortsetzung als SAN
        tmp = board.copy()
        sans = []
        if move is not None and pv and pv[0] == move:
            line = pv[:10]
        elif move is not None:
            line = [move]
        else:
            line = []
        for mv in line:
            try:
                sans.append(tmp.san(mv))
                tmp.push(mv)
            except Exception:
                break
        pv_text = " ".join(sans)
        if move is not None and pv and pv[0] != move:
            alt = board.copy()
            alt_sans = []
            for mv in pv[:6]:
                try:
                    alt_sans.append(alt.san(mv))
                    alt.push(mv)
                except Exception:
                    break
            pv_text += f"    (Engine-Hauptlinie: {' '.join(alt_sans)})"
        if move is not None:
            piece = board.piece_at(move.from_square)
            glyph = UNICODE_PIECES.get(piece.symbol(), "") if piece else ""
            who = "dich" if board.turn == my_color else "Gegner"
            move_text = (f"Bester Zug für {who}: {glyph} {board.san(move)} "
                         f"({chess.square_name(move.from_square)} → {chess.square_name(move.to_square)})")
        else:
            move_text = "Bester Zug: —"
        side_white = my_color == chess.WHITE
        elo_short = self.settings.get("elo", "").split()[0]
        side_name = "Weiß" if side_white else "Schwarz"
        fen = board.fen()
        self.analyzed_key = key
        self.need_analysis = False
        self.last_best_move = move

        def show():
            self.eval_text.set(f"Bewertung ({side_name}, {elo_short}): {val}")
            self.best_move_label.set(move_text)
            self.best_text.set(pv_text or "Keine Fortsetzung verfügbar")
            self.fen.set(fen)
            self.draw_bar(bar, side_white)
            self._draw_board(board, flipped, move)
            self.status.set("Analyse aktuell." if board.turn == my_color else "Analyse für die Gegenseite (Option 'Nur wenn ich am Zug bin' aus).")

        self.ui(show)

    # ------------------------------------------------------------------ Debug
    def save_debug(self):
        try:
            self._snapshot_settings()
            img = self.capture()
            with self.state_lock:
                obs = self.vision.observe(img)
        except Exception as e:
            messagebox.showerror("Debug", str(e))
            return
        os.makedirs(DEBUG_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        png = os.path.join(DEBUG_DIR, f"{stamp}_brett.png")
        txt = os.path.join(DEBUG_DIR, f"{stamp}_felder.txt")
        try:
            ok, enc = cv2.imencode(".png", img)
            if ok:
                enc.tofile(png)
            lines = []
            tr = self.session.tracker
            lines.append(f"Tracker-FEN: {tr.board.fen() if tr.synced else '— (nicht synchronisiert)'}")
            lines.append(f"Ausrichtung gelernt: {'Schwarz unten' if self.vision.flipped_learned else 'Weiß unten'}; "
                         f"e_thr={self.vision.e_thr:.2f} sim_gate={self.vision.sim_gate:.2f}")
            lines.append("Zeile/Spalte (0=oben/links): belegt, weiß%, Energie, Ähnlichkeit, Top-3 (Symbol:Score)")
            for r in range(8):
                for c in range(8):
                    i = r * 8 + c
                    top = np.argsort(-obs.scores[i])[:3]
                    tops = " ".join(f"{SYMS[k]}:{obs.scores[i][k]:.2f}" for k in top)
                    lines.append(f"[{r},{c}] occ={obs.occ[i]:.2f} weiß={obs.pwhite[i]:.2f} "
                                 f"E={obs.ratio[i]:.2f} sim={obs.simmax[i]:.2f}  {tops}")
            with open(txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self.status.set(f"Debug gespeichert: {png}")
        except Exception as e:
            messagebox.showerror("Debug", str(e))

    def close(self):
        self.running = False
        try:
            if self.engine:
                self.engine.quit()
        except Exception:
            pass
        self.root.destroy()


def _enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


if __name__ == "__main__":
    _enable_dpi_awareness()
    root = tk.Tk()
    app = Analyzer(root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()