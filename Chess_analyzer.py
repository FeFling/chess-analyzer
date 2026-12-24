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
import tkinter.font as tkfont
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageDraw

APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
RESOURCE_DIR = getattr(sys, "_MEIPASS", APP_DIR)
CONFIG = os.path.join(APP_DIR, "config.json")
TEMPLATES = os.path.join(APP_DIR, "templates.npz")
DEBUG_DIR = os.path.join(APP_DIR, "debug")
PIECE_DIR = os.path.join(RESOURCE_DIR, "piece_assets")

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


def _piece_art(symbol, size):
    """Render a crisp, outlined Staunton-style piece without font glyphs."""
    scale = 4
    s = max(32, int(size)) * scale
    image = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    white = symbol.isupper()
    ink = (20, 22, 24, 255)
    fill = (250, 247, 237, 255) if white else (54, 55, 57, 255)
    shade = (190, 190, 181, 255) if white else (35, 36, 38, 255)

    def poly(points, color=fill, width=3):
        pts = [(int(x * s / 100), int(y * s / 100)) for x, y in points]
        d.polygon(pts, fill=color)
        d.line(pts + [pts[0]], fill=ink, width=max(2, int(width * s / 100)), joint="curve")

    def ell(box, color=fill, width=3):
        b = [int(v * s / 100) for v in box]
        d.ellipse(b, fill=color, outline=ink, width=max(2, int(width * s / 100)))

    def line(points, color=ink, width=3):
        pts = [(int(x * s / 100), int(y * s / 100)) for x, y in points]
        d.line(pts, fill=color, width=max(2, int(width * s / 100)), joint="curve")

    # Shared stepped foot, with a small lower-edge shadow matching the reference.
    d.rounded_rectangle((int(.19*s), int(.78*s), int(.81*s), int(.88*s)), radius=int(.035*s), fill=shade, outline=ink, width=max(2, int(.035*s)))
    d.rounded_rectangle((int(.16*s), int(.84*s), int(.84*s), int(.92*s)), radius=int(.035*s), fill=fill, outline=ink, width=max(2, int(.035*s)))
    line([(20, 86), (80, 86)], width=2)

    kind = symbol.upper()
    if kind == "P":
        poly([(40, 75), (45, 62), (45, 51), (55, 51), (55, 62), (61, 75)])
        ell((34, 24, 66, 56))
        line([(41, 53), (59, 53)], width=3)
    elif kind == "R":
        poly([(29, 75), (32, 38), (68, 38), (71, 75)])
        poly([(24, 16), (37, 16), (37, 25), (45, 25), (45, 16), (55, 16), (55, 25), (63, 25), (63, 16), (76, 16), (74, 39), (26, 39)])
        line([(32, 68), (68, 68)], width=2)
    elif kind == "N":
        poly([(27, 75), (31, 62), (36, 53), (30, 43), (36, 31), (49, 21), (57, 12), (61, 26), (73, 35), (68, 44), (76, 58), (68, 75)])
        ell((42, 28, 47, 33), color=ink, width=1)
        line([(36, 53), (51, 54), (59, 65)], width=2)
    elif kind == "B":
        poly([(27, 75), (33, 62), (43, 55), (38, 44), (36, 34), (43, 23), (50, 17), (58, 24), (63, 37), (60, 51), (70, 62), (74, 75)])
        ell((42, 10, 58, 27), width=3)
        poly([(50, 31), (56, 35), (50, 52)], color=shade, width=2)
    elif kind == "Q":
        poly([(25, 75), (31, 45), (38, 57), (48, 38), (50, 57), (62, 38), (64, 56), (72, 45), (76, 75)])
        for x, y, r in ((26, 36, 7), (40, 20, 6), (50, 30, 7), (60, 20, 6), (74, 36, 7)):
            ell((x-r, y-r, x+r, y+r), width=3)
    elif kind == "K":
        poly([(24, 75), (28, 49), (39, 40), (36, 31), (45, 26), (50, 35), (55, 26), (64, 31), (61, 40), (72, 49), (76, 75)])
        line([(50, 5), (50, 26)], width=5)
        line([(40, 15), (60, 15)], width=5)
        ell((43, 46, 48, 51), color=ink, width=1)
        ell((52, 46, 57, 51), color=ink, width=1)

    # Gentle lower fill highlight, kept inside the silhouette.
    line([(30, 80), (70, 80)], color=(255, 255, 255, 120) if white else (110, 112, 114, 120), width=2)
    return image.resize((max(16, int(size)), max(16, int(size))), Image.Resampling.LANCZOS)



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
    CONFIRM_SECS = 0.10  # ... und mindestens so lange stabil (Schutz vor Zwischenbildern der Zuganimation)
    LOST_AFTER = 4       # so viele unklare Frames mit deutlicher Abweichung -> neu synchronisieren

    def __init__(self, vision):
        self.vision = vision
        self.tracker = GameTracker()
        self._pend_key, self._pend_n, self._pend_t0 = None, 0, 0.0
        self._lost_n = 0
        self._sync_key, self._sync_n = None, 0

    def reset(self):
        self.tracker = GameTracker()
        self._pend_key, self._pend_n, self._pend_t0 = None, 0, 0.0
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
            now = time.monotonic()
            if dec.key == self._pend_key:
                self._pend_n += 1
            else:
                self._pend_key, self._pend_n, self._pend_t0 = dec.key, 1, now
            if self._pend_n >= self.CONFIRM and now - self._pend_t0 >= self.CONFIRM_SECS:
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


# ====================================================================== Automatische Brett-Erkennung
def _junction_points(gray, p=3, thr=16.0):
    """Findet X-Kreuzungen (4 Quadranten hell/dunkel abwechselnd) - Merkmal eines Schachbretts."""
    g = gray.astype(np.float32)
    M = cv2.boxFilter(g, -1, (p, p), normalize=True, borderType=cv2.BORDER_REPLICATE)
    c = (p + 1) // 2
    H, W = M.shape

    def sh(dy, dx):
        return M[c + dy: H - c + dy, c + dx: W - c + dx]

    tl, tr, bl, br = sh(-c, -c), sh(-c, c - 1), sh(c - 1, -c), sh(c - 1, c - 1)
    S = np.minimum.reduce([np.abs(tl - tr), np.abs(tl - bl), np.abs(br - tr), np.abs(br - bl)])
    S = S - 0.5 * (np.abs(tl - br) + np.abs(tr - bl))
    S = np.maximum(S, 0)
    k = np.ones((5, 5), np.uint8)
    peak = (S == cv2.dilate(S, k)) & (S > thr)
    ys, xs = np.nonzero(peak)
    return np.stack([xs + c, ys + c], axis=1).astype(np.float32), S[ys, xs]


def detect_board(screen, min_size=240, exclude=()):
    """Sucht ein 8x8-Schachbrett im Screenshot (BGR). Gibt (x, y, size, info) in Bildpunkten zurück oder None."""
    H0, W0 = screen.shape[:2]
    f = 2 if max(H0, W0) > 1000 else 1
    gray = cv2.cvtColor(np.ascontiguousarray(screen[:, :, :3]), cv2.COLOR_BGR2GRAY)
    if f > 1:
        gray = cv2.resize(gray, (W0 // f, H0 // f), interpolation=cv2.INTER_AREA)
    pts, _ = _junction_points(gray, p=3 if f > 1 else 4)
    for (ex, ey, ew, eh) in exclude:                 # z.B. das eigene Programmfenster
        keep = ~((pts[:, 0] >= ex / f) & (pts[:, 0] <= (ex + ew) / f) & (pts[:, 1] >= ey / f) & (pts[:, 1] <= (ey + eh) / f))
        pts = pts[keep]
    n = len(pts)
    if n < 30 or n > 20000:
        return None
    if n > 4000:                                    # sehr unruhiger Bildschirm: nur die stärksten
        pts = pts[:4000]
        n = 4000
    # Abstands-Abstimmung: Punkte in gleicher Zeile/Spalte im Abstand = Feldgröße
    dx = pts[None, :, 0] - pts[:, None, 0]
    dy = pts[None, :, 1] - pts[:, None, 1]
    lo, hi = max(8, min_size // 8 // f), 160 // f + 20
    votes = np.zeros(hi + 2, np.float32)
    for a, b in ((np.abs(dy) <= 1.5, dx), (np.abs(dx) <= 1.5, dy)):
        m = a & (b >= lo) & (b <= hi)
        v = np.round(b[m]).astype(np.int32)
        votes += np.bincount(v, minlength=hi + 2)[: hi + 2]
    votes = votes + np.roll(votes, 1) + np.roll(votes, -1)
    cand = [int(i) for i in np.argsort(-votes)[:6] if votes[i] > 40]
    best = None
    occ = np.zeros(gray.shape, np.uint8)
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    for s0 in cand:
        r = max(2, int(0.12 * s0))
        occ[:] = 0
        occ[yi, xi] = 1
        occd = cv2.dilate(occ, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        for s in (s0 - 0.5, s0, s0 + 0.5):
            ii, jj = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
            ox = pts[:, 0:1] + ii.ravel()[None, :] * s
            oy = pts[:, 1:2] + jj.ravel()[None, :] * s
            ix = np.clip(np.round(ox).astype(int), 0, gray.shape[1] - 1)
            iy = np.clip(np.round(oy).astype(int), 0, gray.shape[0] - 1)
            inside = (ox < gray.shape[1]) & (oy < gray.shape[0])
            hits = (occd[iy, ix] > 0) & inside
            score = hits.sum(axis=1)
            k = int(np.argmax(score))
            if best is None or (int(score[k]), s) > (best[0], best[3]):
                best = (int(score[k]), float(pts[k, 0]), float(pts[k, 1]), float(s))
    if best is None or best[0] < 34:
        return None
    hits, x0, y0, s = best
    size = 8 * s * f
    if size < min_size:
        return None
    rect = (int(round((x0 - s) * f)), int(round((y0 - s) * f)), int(round(size)))
    ref = refine_board_rect(screen, (rect[0], rect[1], rect[2], rect[2]))
    if ref is not None and max(abs(ref[0] - rect[0]), abs(ref[1] - rect[1]), abs(ref[2] - rect[2])) <= 0.1 * rect[2]:
        return ref[0], ref[1], ref[2], dict(hits=hits, refined=True)
    return rect[0], rect[1], rect[2], dict(hits=hits, refined=False)


def looks_like_start(img):
    """Prüft (ohne gelernte Muster), ob ein normalisiertes Brettbild die Grundstellung zeigt."""
    cells = BoardVision.cells(img)
    feats = [BoardVision._features(c) for c in cells]
    e = np.array([f[1] for f in feats]).reshape(8, 8)
    luma = np.array([f[2] for f in feats]).reshape(8, 8)
    vec = np.array([f[0] / max(np.linalg.norm(f[0]), 1e-6) for f in feats]).reshape(8, 8, -1)
    full = e[[0, 1, 6, 7]]
    ref = float(np.median(full))
    info = dict(ok=False)
    if ref <= 0 or full.min() < 0.22 * ref or e[2:6].max() > 0.15 * ref:
        info["why"] = "Belegung passt nicht zur Grundstellung"
        return False, info
    top, bot = float(np.median(luma[[0, 1]])), float(np.median(luma[[6, 7]]))
    if abs(top - bot) < 40:
        info["why"] = "Farben der Seiten nicht unterscheidbar"
        return False, info
    mid = 0.5 * (top + bot)
    side_top = luma[[0, 1]] > mid
    side_bot = luma[[6, 7]] > mid
    if top > bot:
        agree = side_top.sum() + (~side_bot).sum()
    else:
        agree = (~side_top).sum() + side_bot.sum()
    if agree < 30:
        info["why"] = "Farben je Seite uneinheitlich"
        return False, info
    sims = []
    for r in (1, 6):                                        # Bauernreihen: alle gleich
        v = vec[r]
        c = v @ v.T
        sims.append(float((c.sum() - 8) / 56))
    for r in (0, 7):                                        # Grundreihen symmetrisch
        for a, b in ((0, 7), (1, 6), (2, 5)):
            sims.append(float(vec[r, a] @ vec[r, b]))
    info.update(min_sim=min(sims), mean_sim=float(np.mean(sims)))
    if min(sims) < 0.6 or np.mean(sims) < 0.8:
        info["why"] = "Figuren sehen nicht wie die Grundstellung aus"
        return False, info
    info["ok"] = True
    return True, info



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
        return (False, None, 20, 3.0)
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


# ====================================================================== Design / Widgets
# A restrained slate-and-paper palette keeps the board as the visual focus.
BG, PANEL, PANEL2, BORDER = "#0f1720", "#18232d", "#1d2b36", "#30424f"
FG, MUTED = "#eef3f7", "#a3b3c0"
ACCENT, ACCENT_H = "#4f9fd5", "#72b8e5"
DANGER, WARN, BLUE = "#dd716b", "#d8ad5d", "#7bbce5"
FONT, MONO = "Segoe UI", "Consolas"


def make_app_icon(size=256):
    """Programm-Icon (weißer Bauer auf grünem Grund), ohne externe Dateien."""
    s = size * 4
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.22), fill=(31, 140, 66, 255))
    d.rounded_rectangle([0, 0, s - 1, int(s * 0.5)], radius=int(s * 0.22), fill=(47, 180, 87, 255))
    d.rectangle([0, int(s * 0.3), s - 1, int(s * 0.5)], fill=(47, 180, 87, 255))
    d.rounded_rectangle([0, int(s * 0.3), s - 1, s - 1], radius=int(s * 0.22), fill=(31, 140, 66, 255))
    d.rectangle([0, int(s * 0.3), s - 1, int(s * 0.5)], fill=(39, 160, 76, 255))
    cx, w = s / 2, (255, 255, 255, 255)
    d.ellipse([cx - s * 0.12, s * 0.17, cx + s * 0.12, s * 0.41], fill=w)
    d.polygon([(cx - s * 0.07, s * 0.38), (cx + s * 0.07, s * 0.38), (cx + s * 0.17, s * 0.66), (cx - s * 0.17, s * 0.66)], fill=w)
    d.rounded_rectangle([cx - s * 0.12, s * 0.37, cx + s * 0.12, s * 0.43], radius=int(s * 0.03), fill=w)
    d.rounded_rectangle([cx - s * 0.27, s * 0.66, cx + s * 0.27, s * 0.76], radius=int(s * 0.04), fill=w)
    return img.resize((size, size), Image.LANCZOS)


def _rr(c, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


class StatusVar:
    """StringVar-ähnlich, aber mit Rückruf für die Statusleiste."""
    def __init__(self, text=""):
        self._t, self._cb = text, None

    def set(self, t):
        self._t = t
        if self._cb:
            self._cb(t)

    def get(self):
        return self._t


class FlatButton(tk.Canvas):
    KINDS = {
        "default": (PANEL2, "#2a3441", FG, BORDER),
        "primary": (ACCENT, ACCENT_H, "#ffffff", ACCENT),
        "danger": (DANGER, "#ff6b64", "#ffffff", DANGER),
        "ghost": (PANEL, PANEL2, MUTED, BORDER),
    }

    def __init__(self, master, text, command, kind="default", height=34, padx=16, minwidth=0, size=10):
        self._font = tkfont.Font(family=FONT, size=size, weight="bold")
        self.text, self.command, self.kind, self._padx, self._minw = text, command, kind, padx, minwidth
        self._bh, self._bw = height, max(minwidth, self._font.measure(text) + 2 * padx)
        super().__init__(master, width=self._bw, height=height, bg=master.cget("bg"),
                         highlightthickness=0, bd=0, cursor="hand2")
        self._bhover = False
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<ButtonRelease-1>", self._click)
        self._draw()

    def _set_hover(self, v):
        self._bhover = v
        self._draw()

    def _click(self, e):
        if 0 <= e.x <= self._bw and 0 <= e.y <= self._bh and self.command:
            self.command()

    def _draw(self):
        bg, hov, fg, bd = self.KINDS[self.kind]
        self.delete("all")
        _rr(self, 1, 1, self._bw - 1, self._bh - 1, 9, fill=hov if self._bhover else bg, outline=bd)
        self.create_text(self._bw / 2, self._bh / 2, text=self.text, fill=fg, font=self._font)

    def set(self, text=None, kind=None):
        if text is not None:
            self.text = text
            self._bw = max(self._minw, self._font.measure(text) + 2 * self._padx)
            self.configure(width=self._bw)
        if kind is not None:
            self.kind = kind
        self._draw()


class ToggleRow(tk.Frame):
    def __init__(self, master, text, var, command=None):
        super().__init__(master, bg=master.cget("bg"), cursor="hand2")
        self.var, self.command = var, command
        self.sw = tk.Canvas(self, width=40, height=22, bg=self.cget("bg"), highlightthickness=0, bd=0)
        self.sw.pack(side="left")
        self.lbl = tk.Label(self, text=text, bg=self.cget("bg"), fg=FG, font=(FONT, 10), anchor="w", justify="left")
        self.lbl.pack(side="left", padx=10)
        for w in (self, self.sw, self.lbl):
            w.bind("<Button-1>", self._click)
        var.trace_add("write", lambda *a: self._draw())
        self._draw()

    def _click(self, e=None):
        self.var.set(not self.var.get())
        if self.command:
            self.command()

    def _draw(self):
        on = bool(self.var.get())
        self.sw.delete("all")
        _rr(self.sw, 1, 1, 39, 21, 10, fill=ACCENT if on else "#3b4552", outline="")
        x = 29 if on else 11
        self.sw.create_oval(x - 8, 3, x + 8, 19, fill="#ffffff", outline="")


class _Win32Layer:
    """Natives, pixelweise transparentes, klick-durchlässiges Fenster (nur Windows)."""
    CLASS_NAME = "ChessAIAnalyzerOverlay"

    def __init__(self):
        from ctypes import wintypes as wt
        if sys.platform != "win32":
            raise OSError("nur Windows")
        self.wt = wt
        u = self.u = ctypes.WinDLL("user32", use_last_error=True)
        g = self.g = ctypes.WinDLL("gdi32", use_last_error=True)
        k = ctypes.WinDLL("kernel32", use_last_error=True)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                        ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                        ("biClrImportant", wt.DWORD)]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 1)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                        ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]

        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                        ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                        ("lpszClassName", wt.LPCWSTR)]

        self.BITMAPINFO, self.BLENDFUNCTION = BITMAPINFO, BLENDFUNCTION
        u.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        u.DefWindowProcW.restype = ctypes.c_ssize_t
        u.RegisterClassW.argtypes, u.RegisterClassW.restype = [ctypes.POINTER(WNDCLASSW)], wt.ATOM
        u.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
        u.CreateWindowExW.restype = wt.HWND
        u.ShowWindow.argtypes, u.ShowWindow.restype = [wt.HWND, ctypes.c_int], wt.BOOL
        u.DestroyWindow.argtypes, u.DestroyWindow.restype = [wt.HWND], wt.BOOL
        u.GetDC.argtypes, u.GetDC.restype = [wt.HWND], wt.HDC
        u.ReleaseDC.argtypes, u.ReleaseDC.restype = [wt.HWND, wt.HDC], ctypes.c_int
        u.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
        u.SetWindowPos.restype = wt.BOOL
        u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wt.HWND, wt.DWORD], wt.BOOL
        u.UpdateLayeredWindow.argtypes = [wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE), wt.HDC,
                                          ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(BLENDFUNCTION), wt.DWORD]
        u.UpdateLayeredWindow.restype = wt.BOOL
        g.CreateCompatibleDC.argtypes, g.CreateCompatibleDC.restype = [wt.HDC], wt.HDC
        g.CreateDIBSection.argtypes = [wt.HDC, ctypes.POINTER(BITMAPINFO), wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                       wt.HANDLE, wt.DWORD]
        g.CreateDIBSection.restype = wt.HBITMAP
        g.SelectObject.argtypes, g.SelectObject.restype = [wt.HDC, wt.HGDIOBJ], wt.HGDIOBJ
        g.DeleteObject.argtypes, g.DeleteObject.restype = [wt.HGDIOBJ], wt.BOOL
        g.DeleteDC.argtypes, g.DeleteDC.restype = [wt.HDC], wt.BOOL
        k.GetModuleHandleW.argtypes, k.GetModuleHandleW.restype = [wt.LPCWSTR], wt.HMODULE

        self._proc = WNDPROC(lambda h, m, w, l: u.DefWindowProcW(h, m, w, l))     # Referenz behalten!
        hinst = k.GetModuleHandleW(None)
        wc = WNDCLASSW()
        wc.lpfnWndProc, wc.hInstance, wc.lpszClassName = self._proc, hinst, self.CLASS_NAME
        if not u.RegisterClassW(ctypes.byref(wc)) and ctypes.get_last_error() != 1410:     # 1410 = schon registriert
            raise OSError("RegisterClassW fehlgeschlagen")
        # LAYERED | TRANSPARENT | TOPMOST | TOOLWINDOW | NOACTIVATE ; WS_POPUP
        ex = 0x00080000 | 0x00000020 | 0x00000008 | 0x00000080 | 0x08000000
        self.hwnd = u.CreateWindowExW(ex, self.CLASS_NAME, "Chess AI Overlay", 0x80000000, 0, 0, 1, 1,
                                      None, None, hinst, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW fehlgeschlagen")
        # aus Bildschirmaufnahmen ausnehmen (Windows 10 ab 2004): die Erkennung sieht den Pfeil nicht
        self.excluded = bool(u.SetWindowDisplayAffinity(self.hwnd, 0x11))
        self.shown = False

    def update(self, bgra, x, y):
        """bgra: (h, w, 4) uint8, vormultipliziert. Gibt True bei Erfolg zurück."""
        wt, u, g = self.wt, self.u, self.g
        h, w = bgra.shape[:2]
        bgra = np.ascontiguousarray(bgra)
        hdc_screen = u.GetDC(None)
        hdc_mem = g.CreateCompatibleDC(hdc_screen)
        hbm = None
        ok = False
        try:
            bmi = self.BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(bmi.bmiHeader)
            bmi.bmiHeader.biWidth, bmi.bmiHeader.biHeight = w, -h
            bmi.bmiHeader.biPlanes, bmi.bmiHeader.biBitCount, bmi.bmiHeader.biCompression = 1, 32, 0
            bits = ctypes.c_void_p()
            hbm = g.CreateDIBSection(hdc_screen, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbm or not bits.value:
                return False
            ctypes.memmove(bits.value, bgra.ctypes.data, w * h * 4)
            old = g.SelectObject(hdc_mem, hbm)
            if not self.shown:
                u.ShowWindow(self.hwnd, 4)                       # SW_SHOWNOACTIVATE
                self.shown = True
            dst, size, src = wt.POINT(int(x), int(y)), wt.SIZE(w, h), wt.POINT(0, 0)
            blend = self.BLENDFUNCTION(0, 0, 255, 1)             # AC_SRC_OVER, 255, AC_SRC_ALPHA
            ok = bool(u.UpdateLayeredWindow(self.hwnd, hdc_screen, ctypes.byref(dst), ctypes.byref(size), hdc_mem,
                                            ctypes.byref(src), 0, ctypes.byref(blend), 2))   # ULW_ALPHA
            g.SelectObject(hdc_mem, old)
            # HWND_TOPMOST, nicht aktivieren, nicht bewegen/skalieren
            u.SetWindowPos(self.hwnd, wt.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
        finally:
            if hbm:
                g.DeleteObject(hbm)
            g.DeleteDC(hdc_mem)
            u.ReleaseDC(None, hdc_screen)
        return ok

    def hide(self):
        if self.shown:
            self.u.ShowWindow(self.hwnd, 0)
            self.shown = False

    def destroy(self):
        try:
            self.u.DestroyWindow(self.hwnd)
        except Exception:
            pass


class BoardOverlay:
    """Pfeil-Overlay über dem Brett. Windows: natives Fenster mit Kantenglättung; sonst einfacher Tk-Fallback."""
    KEY = "#010203"

    def __init__(self, root):
        self.root = root
        self.mode = None            # "native" | "tk"
        self.native = None
        self.win = self.cv = None
        self.excluded = False       # von Bildschirmaufnahmen ausgenommen
        self.visible = False
        self._suspended = False
        self._key = None
        self._last_args = None
        self._prep = None

    @staticmethod
    def supported():
        return sys.platform == "win32" or bool(os.environ.get("CHESS_OVERLAY_FORCE"))

    # ---------------------------------------------------------------- Rendering (PIL, 3x Supersampling)
    @staticmethod
    def render(size, flipped, move, reply=None):
        """Gibt ein vormultipliziertes BGRA-Array (size x size) zurück."""
        SS = 3
        sq = size / 8.0
        S = sq * SS
        W = int(size) * SS

        def ctr(s):
            r, c = sq_to_img(s, flipped)
            return (c + 0.5) * S, (r + 0.5) * S

        pts = [ctr(move.from_square), ctr(move.to_square)]
        if reply is not None:
            pts += [ctr(reply.from_square), ctr(reply.to_square)]
        pad = S * 0.8
        x0 = max(0, int((min(p[0] for p in pts) - pad) // SS) * SS)
        y0 = max(0, int((min(p[1] for p in pts) - pad) // SS) * SS)
        x1 = min(W, int(-(-(max(p[0] for p in pts) + pad) // SS)) * SS)
        y1 = min(W, int(-(-(max(p[1] for p in pts) + pad) // SS)) * SS)
        rw, rh = x1 - x0, y1 - y0
        layer = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))

        def sh(p):
            return p[0] - x0, p[1] - y0

        def arrow(a, b, shaft_hw, head_hw, head_len, fill, outline, ow):
            (ax, ay), (bx, by) = sh(ctr(a)), sh(ctr(b))
            L = math.hypot(bx - ax, by - ay) or 1.0
            ux, uy = (bx - ax) / L, (by - ay) / L
            nx, ny = -uy, ux
            sx, sy = ax + ux * S * 0.20, ay + uy * S * 0.20
            tx, ty = bx - ux * S * 0.05, by - uy * S * 0.05
            hl = min(head_len, 0.7 * math.hypot(tx - sx, ty - sy))
            mx, my = tx - ux * hl, ty - uy * hl
            poly = [(sx + nx * shaft_hw, sy + ny * shaft_hw), (mx + nx * shaft_hw, my + ny * shaft_hw),
                    (mx + nx * head_hw, my + ny * head_hw), (tx, ty),
                    (mx - nx * head_hw, my - ny * head_hw), (mx - nx * shaft_hw, my - ny * shaft_hw),
                    (sx - nx * shaft_hw, sy - ny * shaft_hw)]
            out = []
            for col, grow in ((outline, ow), (fill, 0)):
                m = Image.new("L", (rw, rh), 0)
                d = ImageDraw.Draw(m)
                d.polygon(poly, fill=255)
                d.ellipse([sx - shaft_hw, sy - shaft_hw, sx + shaft_hw, sy + shaft_hw], fill=255)
                if grow:
                    d.line(poly + [poly[0]], fill=255, width=int(2 * grow), joint="curve")
                    d.ellipse([sx - shaft_hw - grow, sy - shaft_hw - grow, sx + shaft_hw + grow, sy + shaft_hw + grow], fill=255)
                    for px, py in poly:
                        d.ellipse([px - grow, py - grow, px + grow, py + grow], fill=255)
                lay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
                lay.paste(Image.new("RGBA", (rw, rh), col), (0, 0), m)
                out.append(lay)
            return Image.alpha_composite(out[0], out[1])

        # Felder markieren
        dr = ImageDraw.Draw(layer)
        for s, alpha, border in ((move.from_square, 70, False), (move.to_square, 105, True)):
            r, c = sq_to_img(s, flipped)
            box = [c * S - x0, r * S - y0, (c + 1) * S - x0 - 1, (r + 1) * S - y0 - 1]
            dr.rectangle(box, fill=(46, 204, 113, alpha))
            if border:
                dr.rectangle(box, outline=(30, 190, 95, 235), width=max(2, int(S * 0.045)))
        if reply is not None:
            layer = Image.alpha_composite(layer, arrow(reply.from_square, reply.to_square, S * 0.050, S * 0.150, S * 0.26,
                                                       (255, 160, 30, 225), (84, 46, 0, 225), S * 0.016))
        layer = Image.alpha_composite(layer, arrow(move.from_square, move.to_square, S * 0.085, S * 0.215, S * 0.36,
                                                   (36, 218, 102, 238), (5, 66, 28, 240), S * 0.022))
        a = np.asarray(layer, dtype=np.float32)
        a[..., :3] *= a[..., 3:4] / 255.0                                   # vormultiplizieren
        small = a.reshape(rh // SS, SS, rw // SS, SS, 4).mean(axis=(1, 3))   # Box-Filter = Antialiasing
        out = np.zeros((int(size), int(size), 4), np.uint8)
        px0, py0 = x0 // SS, y0 // SS
        bgra = np.empty(small.shape, np.uint8)
        bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = (np.clip(small[..., 2] + 0.5, 0, 255), np.clip(small[..., 1] + 0.5, 0, 255),
                                                                  np.clip(small[..., 0] + 0.5, 0, 255), np.clip(small[..., 3] + 0.5, 0, 255))
        out[py0: py0 + small.shape[0], px0: px0 + small.shape[1]] = bgra
        return out

    def prepare(self, size, flipped, move, reply):
        """Pfeil schon im Analyse-Thread rendern, damit die Oberfläche nie stockt."""
        if sys.platform != "win32":
            return
        try:
            key = (int(size), flipped, move.uci(), reply.uci() if reply else None)
            self._prep = (key, self.render(int(size), flipped, move, reply))
        except Exception:
            self._prep = None

    # ---------------------------------------------------------------- Anzeige
    def _init_mode(self):
        if sys.platform == "win32":
            try:
                self.native = _Win32Layer()
                self.excluded = self.native.excluded
                self.mode = "native"
                return
            except Exception:
                traceback.print_exc()
                self.native = None
        self.mode = "tk"

    def _tk_create(self):
        win = tk.Toplevel(self.root)
        win.withdraw()
        win.overrideredirect(True)
        win.configure(bg=self.KEY)
        for attr, val in (("-topmost", True), ("-transparentcolor", self.KEY)):
            try:
                win.attributes(attr, val)
            except tk.TclError:
                pass
        self.cv = tk.Canvas(win, bg=self.KEY, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True)
        self.win = win
        if sys.platform == "win32":
            try:
                from ctypes import wintypes as wt
                u = ctypes.windll.user32
                u.GetAncestor.argtypes, u.GetAncestor.restype = [wt.HWND, ctypes.c_uint], wt.HWND
                u.GetWindowLongW.argtypes, u.GetWindowLongW.restype = [wt.HWND, ctypes.c_int], ctypes.c_long
                u.SetWindowLongW.argtypes, u.SetWindowLongW.restype = [wt.HWND, ctypes.c_int, ctypes.c_long], ctypes.c_long
                u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wt.HWND, wt.DWORD], wt.BOOL
                win.deiconify()
                win.update_idletasks()
                hwnd = u.GetAncestor(win.winfo_id(), 2) or win.winfo_id()
                ex = u.GetWindowLongW(hwnd, -20)
                u.SetWindowLongW(hwnd, -20, ex | 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000)
                self.excluded = bool(u.SetWindowDisplayAffinity(hwnd, 0x11))
            except Exception:
                traceback.print_exc()

    def show(self, rect, flipped, move, reply=None):
        key = (rect, flipped, move.uci(), reply.uci() if reply else None)
        self._last_args = (rect, flipped, move, reply)
        if self.visible and key == self._key:
            return
        if self.mode is None:
            self._init_mode()
        x, y, w, h = rect
        if self.mode == "native":
            try:
                pk = (int(w), flipped, move.uci(), reply.uci() if reply else None)
                prep = self._prep
                img = prep[1] if prep and prep[0] == pk else self.render(w, flipped, move, reply)
                ok = self.native.update(img, x, y)
            except Exception:
                traceback.print_exc()
                ok = False
            if not ok:                                   # Fallback auf Tk
                self.native.destroy()
                self.native, self.mode = None, "tk"
            else:
                self.visible, self._suspended, self._key = True, False, key
                return
        if self.win is None:
            self._tk_create()
        self.win.geometry(f"{w}x{h}+{x}+{y}")
        self.win.deiconify()
        self.visible, self._suspended, self._key = True, False, key
        self._tk_draw(w, flipped, move, reply)
        try:
            self.win.attributes("-topmost", True)
            self.win.lift()
        except tk.TclError:
            pass

    def _tk_draw(self, size, flipped, move, reply):
        cv, sq = self.cv, size / 8.0
        cv.delete("all")

        def center(s):
            r, c = sq_to_img(s, flipped)
            return (c + 0.5) * sq, (r + 0.5) * sq

        def arrow(a, b, color, width, outline):
            x1, y1 = center(a)
            x2, y2 = center(b)
            L = math.hypot(x2 - x1, y2 - y1) or 1.0
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            sx, sy, ex, ey = x1 + ux * sq * 0.25, y1 + uy * sq * 0.25, x2 - ux * sq * 0.08, y2 - uy * sq * 0.08
            for col, wd, g in ((outline, width + sq * 0.07, sq * 0.04), (color, width, 0)):
                cv.create_line(sx, sy, ex, ey, fill=col, width=wd, arrow=tk.LAST, capstyle=tk.ROUND,
                               arrowshape=(sq * 0.34 + g, sq * 0.40 + g, sq * 0.19 + g))

        for s in (move.from_square, move.to_square):
            r, c = sq_to_img(s, flipped)
            cv.create_rectangle(c * sq + 3, r * sq + 3, (c + 1) * sq - 3, (r + 1) * sq - 3, outline="#1ed760", width=4)
        if reply is not None:
            arrow(reply.from_square, reply.to_square, "#ff9f1a", sq * 0.09, "#3a2200")
        arrow(move.from_square, move.to_square, "#1ed760", sq * 0.17, "#06210f")

    def hide(self):
        if self.visible:
            if self.mode == "native" and self.native:
                self.native.hide()
            elif self.win is not None:
                self.win.withdraw()
        self.visible = self._suspended = False
        self._key = None

    def hide_temp(self):
        if self.visible and not self._suspended:
            if self.mode == "native" and self.native:
                self.native.hide()
            elif self.win is not None:
                self.win.withdraw()
            self._suspended = True

    def show_temp(self):
        if self.visible and self._suspended and self._last_args:
            self._suspended = False
            self._key, self.visible = None, False        # erzwingt Neuzeichnen
            self.show(*self._last_args)

    def destroy(self):
        try:
            self.u.DestroyWindow(self.hwnd)
        except Exception:
            pass


# ====================================================================== Anwendung
SPEEDS = {"Maximal": 0.02, "Schnell": 0.04, "Normal": 0.1, "Sparsam": 0.4}


class Chip(tk.Frame):
    """Kleiner Status-Chip: farbiger Punkt + Text."""
    def __init__(self, master):
        super().__init__(master, bg=PANEL2, highlightbackground=BORDER, highlightthickness=1)
        self.dot = tk.Canvas(self, width=10, height=10, bg=PANEL2, highlightthickness=0, bd=0)
        self.dot.pack(side="left", padx=(8, 5), pady=6)
        self._id = self.dot.create_oval(1, 1, 9, 9, fill=MUTED, outline="")
        self.lbl = tk.Label(self, text="", bg=PANEL2, fg=FG, font=(FONT, 9))
        self.lbl.pack(side="left", padx=(0, 9))
        self._state = None

    def set(self, text, color):
        if self._state == (text, color):
            return
        self._state = (text, color)
        self.lbl.configure(text=text)
        self.dot.itemconfigure(self._id, fill=color)


class Analyzer:
    def __init__(self, root):
        self.root = root
        root.title("Chess AI Analyzer")
        self.running = False
        self.engine = None
        self.board_rect = None
        self._piece_cache = {}
        self._piece_photo_cache = {}
        for piece_symbol in SYMS:
            side = "w" if piece_symbol.isupper() else "b"
            asset = os.path.join(PIECE_DIR, f"{side}_{piece_symbol.lower()}.png")
            if os.path.isfile(asset):
                self._piece_cache[piece_symbol] = Image.open(asset).convert("RGBA")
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
        self._best = None                        # (Zug, erwartete Antwort) - immer atomar gesetzt
        self.consecutive_errors = 0
        self._engine_cfg_key = None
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
        self.status = StatusVar("Bereit. Klicke auf ⚡ Auto-Einrichtung oder einfach auf Start.")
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
        self._find_stockfish()
        self._ui()
        root.update_idletasks()
        w, h = max(1100, root.winfo_reqwidth()), root.winfo_reqheight()
        root.geometry(f"{w}x{h}")
        root.minsize(w, h)
        self._snapshot_settings()
        self._draw_board(None, False, None)
        if self.vision.ready and self.board_rect:
            self.status.set("Muster geladen. Start drücken – die Stellung wird automatisch eingelesen.")
        self._sync_run_button()
        self._poll_ui()

    # ------------------------------------------------------------------ UI
    def _apply_theme(self):
        root = self.root
        root.configure(bg=BG)
        st = ttk.Style(root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        common = dict(fieldbackground=PANEL2, background=PANEL2, foreground=FG, bordercolor=BORDER,
                      lightcolor=PANEL2, darkcolor=PANEL2, arrowcolor=MUTED, padding=5,
                      selectbackground=PANEL2, selectforeground=FG)
        st.configure("Dark.TCombobox", **common)
        st.configure("Dark.TSpinbox", **common)
        st.map("Dark.TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)],
               background=[("active", "#2a3441")], arrowcolor=[("active", FG)],
               selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", FG)])
        st.map("Dark.TSpinbox", background=[("active", "#2a3441")], arrowcolor=[("active", FG)])
        root.option_add("*TCombobox*Listbox.background", PANEL2)
        root.option_add("*TCombobox*Listbox.foreground", FG)
        root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        try:
            ico = make_app_icon(64)
            self._icon_ref = ImageTk.PhotoImage(ico)
            root.iconphoto(True, self._icon_ref)
        except Exception:
            pass
        if sys.platform == "win32":                 # dunkle Titelleiste
            try:
                root.update()
                hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                val = ctypes.c_int(1)
                for attr in (20, 19):
                    if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), 4) == 0:
                        break
            except Exception:
                pass

    def _card(self, parent, title=None, pad=16):
        outer = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        inner = tk.Frame(outer, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=pad, pady=pad - 2)
        if title:
            tk.Label(inner, text=title, bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(anchor="w", pady=(0, 8))
        return outer, inner

    def _ui(self):
        self._apply_theme()
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill="both", expand=True, padx=24, pady=20)

        # ---- Kopfzeile
        top = tk.Frame(outer, bg=BG)
        top.pack(fill="x", pady=(0, 2))
        self._logo = ImageTk.PhotoImage(make_app_icon(44))
        tk.Label(top, image=self._logo, bg=BG).pack(side="left")
        tt = tk.Frame(top, bg=BG)
        tt.pack(side="left", padx=12)
        tk.Label(tt, text="Chess AI Analyzer", bg=BG, fg=FG, font=(FONT, 19, "bold")).pack(anchor="w")
        tk.Label(tt, text="Live board · move tracking · Stockfish", bg=BG, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        self.run_btn = FlatButton(top, "▶  Start", self._toggle_run, kind="primary", height=40, minwidth=130, size=11)
        self.run_btn.pack(side="right")

        # ---- Statusleiste
        bottom = tk.Frame(outer, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bottom.pack(side="bottom", fill="x", pady=(12, 0))
        self.dot = tk.Canvas(bottom, width=14, height=14, bg=PANEL, highlightthickness=0, bd=0)
        self.dot.pack(side="left", padx=(14, 8), pady=10)
        self._dot_id = self.dot.create_oval(2, 2, 12, 12, fill=MUTED, outline="")
        self.status_lbl = tk.Label(bottom, text="", bg=PANEL, fg=FG, font=(FONT, 10), anchor="w", justify="left")
        self.status_lbl.pack(side="left", fill="x", expand=True, pady=8)
        bottom.bind("<Configure>", lambda e: self.status_lbl.configure(wraplength=max(300, e.width - 60)))
        self.status._cb = self._render_status
        self._render_status(self.status.get())

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, pady=(14, 0))

        # ---- Links: Brett + Zugliste
        left_card, left = self._card(body, pad=14)
        left_card.pack(side="left", anchor="n")
        row = tk.Frame(left, bg=PANEL)
        row.pack()
        self.board_size = 448
        self.bar = tk.Canvas(row, width=22, height=self.board_size, bg=PANEL, highlightthickness=0, bd=0)
        self.bar.pack(side="left", padx=(0, 8))
        self.bar.bind("<Configure>", lambda e: self.draw_bar(self._bar_adv, self._bar_white))
        self._bar_adv, self._bar_white = 0.0, True
        self.board_canvas = tk.Canvas(row, width=self.board_size, height=self.board_size, bg="#dfe7ef",
                                      highlightthickness=0, bd=0, cursor="arrow")
        self.board_canvas.pack(side="left")
        info = tk.Frame(left, bg=PANEL)
        info.pack(fill="x", pady=(10, 0))
        tk.Label(info, textvariable=self.turn_text, bg=PANEL, fg=FG, font=(FONT, 10, "bold")).pack(side="left")
        tk.Label(info, textvariable=self.detected_side, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="right")
        tk.Label(left, text="ZÜGE", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(anchor="w", pady=(10, 4))
        self.moves_box = tk.Text(left, height=5, width=1, wrap="word", bg=PANEL2, fg="#c9d1d9", relief="flat", bd=0,
                                 font=(MONO, 10), highlightthickness=1, highlightbackground=BORDER, padx=8, pady=6,
                                 state="disabled", cursor="arrow")
        self.moves_box.pack(fill="x")

        # ---- Rechts
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(18, 0))

        c1, f1 = self._card(right, "BESTER ZUG", pad=18)
        c1.pack(fill="x")
        tk.Label(f1, textvariable=self.best_move_label, bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(anchor="w")
        tk.Label(f1, textvariable=self.best_san, bg=PANEL, fg=ACCENT_H, font=(FONT, 38, "bold")).pack(anchor="w", pady=(1, 4))
        ev = tk.Frame(f1, bg=PANEL)
        ev.pack(fill="x")
        tk.Label(ev, textvariable=self.eval_val, bg=PANEL, fg=FG, font=(FONT, 20, "bold")).pack(side="left")
        tk.Label(ev, textvariable=self.eval_text, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="left", padx=12, pady=(8, 0))
        self.pv_label = tk.Label(f1, textvariable=self.best_text, bg=PANEL, fg="#c9d1d9", font=(MONO, 10),
                                 justify="left", anchor="w", wraplength=420)
        self.pv_label.pack(fill="x", pady=(8, 6))
        c1.bind("<Configure>", lambda e: self.pv_label.configure(wraplength=max(200, e.width - 40)))
        fen = tk.Entry(f1, textvariable=self.fen, state="readonly", readonlybackground=PANEL2, fg=MUTED, relief="flat",
                       bd=0, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER, font=(MONO, 9))
        fen.pack(fill="x", ipady=4)

        c2, f2 = self._card(right, "EINRICHTUNG", pad=18)
        c2.pack(fill="x", pady=(12, 0))
        FlatButton(f2, "⚡  Auto-Einrichtung  (Brett suchen & Figuren lernen)", self.auto_setup_click,
                   kind="primary", height=40, size=10).pack(fill="x")
        chips = tk.Frame(f2, bg=PANEL)
        chips.pack(fill="x", pady=(10, 0))
        self.chip_board, self.chip_pat, self.chip_eng = Chip(chips), Chip(chips), Chip(chips)
        for c in (self.chip_board, self.chip_pat, self.chip_eng):
            c.pack(side="left", padx=(0, 8))
        man = tk.Frame(f2, bg=PANEL)
        man.pack(fill="x", pady=(10, 0))
        tk.Label(man, text="Manuell:", bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="left", padx=(0, 8))
        FlatButton(man, "Brett wählen", self.select_board, kind="ghost", height=30, padx=12, size=9).pack(side="left")
        FlatButton(man, "Muster lernen", self.learn_current_board, kind="ghost", height=30, padx=12, size=9).pack(side="left", padx=6)
        FlatButton(man, "Stockfish …", self.choose_engine, kind="ghost", height=30, padx=12, size=9).pack(side="left")

        c3, f3 = self._card(right, "EINSTELLUNGEN", pad=18)
        c3.pack(fill="x", pady=(12, 0))
        g = tk.Frame(f3, bg=PANEL)
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)
        tk.Label(g, text="Spielstärke", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=0, column=0, sticky="w", pady=3)
        elo_cb = ttk.Combobox(g, textvariable=self.elo_mode, values=ELO_PRESETS, state="readonly", width=28, style="Dark.TCombobox")
        elo_cb.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(10, 0), pady=3)
        elo_cb.bind("<<ComboboxSelected>>", lambda e: self._on_elo_change())
        tk.Label(g, text="Scan-Tempo", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=1, column=0, sticky="w", pady=3)
        sp = ttk.Combobox(g, textvariable=self.speed_mode, values=list(SPEEDS), state="readonly", width=10, style="Dark.TCombobox")
        sp.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=3)
        sp.bind("<<ComboboxSelected>>", lambda e: self._save())
        tk.Label(g, text="Monitor", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=1, column=2, sticky="e", padx=(12, 0))
        ttk.Spinbox(g, from_=1, to=8, width=4, textvariable=self.monitor_idx, command=self._save,
                    style="Dark.TSpinbox").grid(row=1, column=3, sticky="e", padx=(8, 0), pady=3)
        tk.Label(g, text="Brettlage", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=2, column=0, sticky="w", pady=3)
        ob = ttk.Combobox(g, textvariable=self.orientation_mode, values=["auto", "white", "black"], state="readonly",
                          width=10, style="Dark.TCombobox")
        ob.grid(row=2, column=1, sticky="w", padx=(10, 0), pady=3)
        ob.bind("<<ComboboxSelected>>", lambda e: self._save())
        tk.Frame(f3, bg=BORDER, height=1).pack(fill="x", pady=10)
        ToggleRow(f3, "Brett automatisch suchen & Figuren lernen", self.auto_mode, self._save).pack(anchor="w", pady=3)
        ToggleRow(f3, "Nur analysieren, wenn ich am Zug bin", self.wait_opponent_move, self._on_wait_change).pack(anchor="w", pady=3)
        ToggleRow(f3, "Overlay mit Pfeil auf dem Brett   (F2)", self.overlay_on, self._on_overlay_toggle).pack(anchor="w", pady=3)
        ToggleRow(f3, "Erwartete Antwort des Gegners als zweiten Pfeil", self.show_reply, self._on_reply_toggle).pack(anchor="w", pady=3)

        r3 = tk.Frame(right, bg=BG)
        r3.pack(fill="x", pady=(12, 0))
        FlatButton(r3, "Jetzt scannen", self.scan_once, kind="ghost").pack(side="left")
        FlatButton(r3, "Stellung neu einlesen", self.reset_round, kind="ghost").pack(side="left", padx=8)
        FlatButton(r3, "Debug speichern", self.save_debug, kind="ghost").pack(side="left")

        self.engine_path.trace_add("write", lambda *a: self._update_engine_disp())
        self._update_engine_disp()
        self._update_chips()
        self._update_moves(None)
        self.root.bind("<F2>", lambda e: (self.overlay_on.set(not self.overlay_on.get()), self._on_overlay_toggle()))

    def _update_chips(self):
        if self.board_rect:
            n = min(self.board_rect[2], self.board_rect[3])
            self.chip_board.set(f"Brett · Monitor {self.settings.get('monitor', 1)} · {n} px", ACCENT)
        else:
            self.chip_board.set("Brett · nicht gefunden", WARN)
        self.chip_pat.set("Muster · gelernt" if self.vision.ready else "Muster · fehlt", ACCENT if self.vision.ready else WARN)
        p = self.engine_path.get().strip()
        ok = bool(p) and os.path.isfile(p)
        self.chip_eng.set("Stockfish · bereit" if ok else "Stockfish · fehlt", ACCENT if ok else DANGER)

    def _update_moves(self, board):
        txt = ""
        if board is not None and board.move_stack:
            try:
                txt = board.root().variation_san(board.move_stack)
            except Exception:
                txt = ""
        if txt == getattr(self, "_moves_txt", None):
            return
        self._moves_txt = txt
        self.moves_box.configure(state="normal")
        self.moves_box.delete("1.0", "end")
        self.moves_box.insert("1.0", txt or "Noch keine Züge")
        self.moves_box.configure(state="disabled")
        self.moves_box.see("end")

    def _on_reply_toggle(self):
        self._save()
        self.need_analysis = True
        self._an_cache = {}

    def _update_engine_disp(self):
        p = self.engine_path.get().strip()
        self.engine_disp.set(os.path.basename(p) if p else "nicht ausgewählt")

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
            self.dot.itemconfigure(self._dot_id, fill=col)
        except tk.TclError:
            pass

    def _sync_run_button(self):
        if self.running:
            self.run_btn.set("■  Stopp", "danger")
        else:
            self.run_btn.set("▶  Start", "primary")

    def _toggle_run(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def _on_overlay_toggle(self):
        if self.overlay_on.get() and not BoardOverlay.supported():
            self.overlay_on.set(False)
            messagebox.showinfo("Overlay", "Das Overlay ist aktuell nur unter Windows verfügbar.")
        self._save()
        self._refresh_overlay()

    def _refresh_overlay(self):
        ov = self.overlay
        best = self._best
        want = (bool(self.overlay_on.get()) and self.board_rect and best is not None
                and self.session.tracker.synced)
        if not want:
            if ov.visible:
                ov.hide()
            return
        try:
            mon, _, _ = self._monitor_info()
            x, y, w, h = self.board_rect
            n = min(w, h)
            reply = best[1] if self.show_reply.get() else None
            ov.show((int(mon["left"] + x), int(mon["top"] + y), n, n), self.session.tracker.flipped, best[0], reply)
        except Exception:
            traceback.print_exc()

    @property
    def last_best_move(self):
        b = self._best
        return b[0] if b else None

    @property
    def last_reply_move(self):
        b = self._best
        return b[1] if b else None

    def _clear_best(self):
        self._best = None

    # ------------------------------------------------------------------ Thread-sichere UI-Hilfen
    def ui(self, fn):
        self.ui_q.put(fn)

    def say(self, text):
        if text == self._last_say:
            return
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
        s = dict(self.settings) if self.settings else dict(
            speed="Schnell", orientation="auto", elo="1500 (Mittel)", wait=True, engine_path="", monitor=1,
            reply=True, auto=True)
        for key, var, conv in (("speed", self.speed_mode, str), ("orientation", self.orientation_mode, str),
                               ("elo", self.elo_mode, str), ("wait", self.wait_opponent_move, bool),
                               ("engine_path", self.engine_path, str), ("monitor", self.monitor_idx, int),
                               ("reply", self.show_reply, bool), ("auto", self.auto_mode, bool),
                               ("overlay", self.overlay_on, bool)):
            try:
                s[key] = conv(var.get())
            except Exception:
                pass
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
                    self.detected_side.set("Du spielst Schwarz (oben: Weiß)" if self.vision.flipped_learned else "Du spielst Weiß")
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
            "speed": self.speed_mode.get(),
            "orientation_mode": self.orientation_mode.get(),
            "monitor": self._safe_get(self.monitor_idx, 1),
            "overlay_on": bool(self.overlay_on.get()),
            "show_reply": bool(self.show_reply.get()),
            "auto_mode": bool(self.auto_mode.get()),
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

    def _find_stockfish(self):
        p = self.engine_path.get().strip()
        if p and os.path.isfile(p):
            return
        try:
            for root_dir, dirs, files in os.walk(APP_DIR):
                if root_dir[len(APP_DIR):].count(os.sep) > 3:
                    dirs[:] = []
                    continue
                for fn in files:
                    low = fn.lower()
                    if low.startswith("stockfish") and (low.endswith(".exe") or "." not in low):
                        self.engine_path.set(os.path.join(root_dir, fn))
                        return
        except Exception:
            pass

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

    def _monitor_info(self):
        mons = self._sct().monitors
        n = len(mons) - 1
        idx = min(max(1, int(self.settings.get("monitor", 1))), max(1, n))
        return mons[idx], idx, n

    def _run_hidden(self, fn):
        """Führt eine Aufnahme aus; blendet das Overlay nur dann kurz aus, wenn es nicht aufnahmefrei ist."""
        ov = self.overlay
        hide = ov.visible and not ov.excluded
        if not hide:
            return fn()
        on_main = threading.current_thread() is threading.main_thread()
        if on_main:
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
            if on_main:
                ov.show_temp()
            else:
                self.ui(ov.show_temp)

    def _grab_screen(self):
        return self._run_hidden(self._grab_full_raw)

    def _grab_full_raw(self):
        for attempt in (0, 1):
            try:
                sct = self._sct()
                mon, _, _ = self._monitor_info()
                return cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
            except Exception:
                self._tls.sct = None
                if attempt:
                    raise

    def _grab_board(self):
        return self._run_hidden(self._grab_board_raw)

    def _grab_board_raw(self):
        """Nur den Brettbereich aufnehmen (viel schneller als der ganze Monitor)."""
        if not self.board_rect:
            raise RuntimeError("Brettbereich fehlt.")
        x, y, w, h = self.board_rect
        n = min(w, h)
        shot = None
        for attempt in (0, 1):
            try:
                sct = self._sct()
                mon, _, _ = self._monitor_info()
                if x < 0 or y < 0 or x + n > mon["width"] or y + n > mon["height"]:
                    raise RuntimeError("Ausgewählter Brettbereich liegt außerhalb des Bildschirms (Monitor prüfen).")
                box = {"left": int(mon["left"] + x), "top": int(mon["top"] + y), "width": int(n), "height": int(n)}
                shot = np.array(sct.grab(box))
                break
            except RuntimeError:
                raise
            except Exception:
                self._tls.sct = None
                if attempt:
                    raise
        img = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        return cv2.resize(img, (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)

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
        return self._grab_board()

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
                self._last_obs = self._last_thumb = None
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
        side = "Schwarz unten" if flipped else "Weiß unten"
        self.detected_side.set("Du spielst Schwarz (oben: Weiß)" if flipped else "Du spielst Weiß")
        changed = ""
        if self.orientation_mode.get() != "auto":
            self.orientation_mode.set("auto")
            changed = " Brettlage wurde auf 'auto' gestellt."
        self._save_templates()
        self._save()
        self._show_tracker_board()
        ok_p, ok_e = info["pieces_ok"], info["empty_ok"]
        self.status.set(f"{label} gelernt ({side}). Selbsttest: Figuren {ok_p}/32, leere Felder {ok_e}/32.{changed}")
        if quiet:
            return
        if ok_p < 32 or ok_e < 32:
            messagebox.showwarning(
                "Gelernt – mit Vorbehalt",
                f"Selbsttest: Figuren {ok_p}/32, leere Felder {ok_e}/32.\n\n"
                "Das Brett sollte in der Grundstellung stehen, ohne Pfeile, Markierungen oder Zughinweise "
                "(Punkte/Ringe) und ohne verdeckende Fenster. Bitte erneut lernen.")
        else:
            messagebox.showinfo("Gelernt", f"Muster inkl. Farbkalibrierung gespeichert ({side}).")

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
    def auto_setup(self):
        """Brett auf den Monitoren suchen und – falls die Grundstellung sichtbar ist – Muster lernen."""
        if self._auto_busy:
            return "busy"
        self._auto_busy = True
        try:
            sct = self._sct()
            mons = sct.monitors
            order = list(range(1, len(mons)))
            cur = int(self.settings.get("monitor", 1))
            if cur in order:
                order.remove(cur)
                order.insert(0, cur)
            found = None
            for idx in order:
                full = self._run_hidden(lambda i=idx: cv2.cvtColor(np.array(sct.grab(mons[i])), cv2.COLOR_BGRA2BGR))
                wx, wy, ww, wh = self._win_rect
                r = detect_board(full, exclude=[(wx - mons[idx]['left'], wy - mons[idx]['top'], ww, wh)])
                if r:
                    found = (idx, full, r)
                    break
            if not found:
                self.say("Kein Schachbrett gefunden – ist das Brett vollständig sichtbar (nicht verdeckt)?")
                return "no_board"
            idx, full, (x, y, s, info) = found
            if self.board_rect != [x, y, s, s] or idx != cur:
                self._last_obs = self._last_thumb = None
            self.board_rect = [x, y, s, s]
            self.settings = {**self.settings, "monitor": idx}
            self.ui(lambda i=idx: (self.monitor_idx.set(i), self._save()))
            img = cv2.resize(full[y: y + s, x: x + s], (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)
            ok_start, _ = looks_like_start(img)
            if ok_start and (not self.vision.ready or self._templates_mismatch(img)):
                return self._auto_learn(img)
            if self.vision.ready:
                self.say(f"Brett gefunden (Monitor {idx}, {s} px).")
                return "ok"
            self.say("Brett gefunden – warte auf die Grundstellung (neue Partie), dann lerne ich die Figuren automatisch.")
            return "not_start"
        except Exception as e:
            traceback.print_exc()
            self.say(f"Fehler bei der Auto-Einrichtung: {e}")
            return "error"
        finally:
            self._auto_busy = False

    def _templates_mismatch(self, img):
        """Passen die gelernten Muster noch zu dem, was auf dem Bildschirm in Grundstellung zu sehen ist?"""
        try:
            with self.state_lock:
                obs = self.vision.observe(img)
            start = chess.Board()
            best = 0
            for fl in (False, True):
                hits = 0
                for r in range(8):
                    for c in range(8):
                        p = start.piece_at(img_to_sq(r, c, fl))
                        i = r * 8 + c
                        if p is None:
                            hits += int(obs.occ[i] < 0.5)
                        else:
                            hits += int(obs.occ[i] >= 0.5 and SYMS[int(np.argmax(obs.scores[i]))] == p.symbol())
                best = max(best, hits)
            return best < 60
        except Exception:
            return True

    def _auto_learn(self, img):
        backup = self.vision.to_arrays() if self.vision.ready else None
        try:
            with self.state_lock:
                flipped, info = self.vision.learn(img)
        except Exception as e:
            self._restore_templates(backup)
            self.say(f"Lernen nicht möglich: {e}")
            return "learn_failed"
        if info["pieces_ok"] < 32 or info["empty_ok"] < 32:
            self._restore_templates(backup)
            self.say(f"Automatisches Lernen verworfen (Selbsttest {info['pieces_ok']}/32, {info['empty_ok']}/32) – "
                     "Pfeile/Markierungen auf dem Brett?")
            return "learn_failed"
        self.ui(lambda: self._after_learn(flipped, info, "Automatisch", quiet=True))
        return "learned"

    def _restore_templates(self, backup):
        with self.state_lock:
            if backup is not None:
                self.vision.from_arrays(backup)
            else:
                self.vision.ready = False

    def _auto_tick(self):
        """Automatik im Scan-Takt. True = diese Runde wurde von der Einrichtung belegt."""
        if self._auto_busy:
            return True
        now = time.time()
        if not self.board_rect:
            if now - self._auto_last >= 1.0:
                self._auto_last = now
                self.say("Suche Schachbrett …")
                self.auto_setup()
            return True
        if not self.vision.ready:
            if now - self._auto_last >= 0.4:
                self._auto_last = now
                try:
                    img = self._grab_board()
                except RuntimeError:
                    self.board_rect = None
                    return True
                if looks_like_start(img)[0]:
                    self._auto_learn(img)
                else:
                    self.say("Brett gefunden – warte auf die Grundstellung (neue Partie starten) …")
            return True
        if self._lost_count >= 6 and now - self._auto_last >= 2.5:
            self._auto_last = now
            self._lost_count = 0
            self.auto_setup()                       # Brett verschoben/andere Figuren? neu suchen, ggf. neu lernen
        return False

    def auto_setup_click(self):
        self.status.set("Suche Schachbrett auf allen Monitoren …")
        threading.Thread(target=self.auto_setup, daemon=True).start()

    def reset_round(self):
        with self.state_lock:
            self.session.reset()
        self._last_obs = self._last_thumb = None
        self._abort_analysis()
        self.need_analysis = True
        self.analyzed_key = None
        self._clear_best()
        self.status.set("Stellung wird beim nächsten Scan neu eingelesen (Annahme: du bist am Zug).")

    def start(self):
        if self.running:
            return
        if not self.vision.ready and not self.auto_mode.get():
            messagebox.showinfo("Muster fehlen", "Bitte zuerst ② 'Muster lernen' (Brett in Grundstellung) ausführen.")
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
            period = SPEEDS.get(self.settings.get("speed", "Schnell"), 0.04)
            end = t0 + period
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
            msg = str(e) or e.__class__.__name__
            if not isinstance(e, RuntimeError):
                traceback.print_exc()
            if self.settings.get("auto") and ("Bereich" in msg or "außerhalb" in msg):
                self.board_rect = None               # Brett wird automatisch neu gesucht
                self._last_obs = self._last_thumb = None
            self.say(f"Fehler: {msg}" if self.consecutive_errors > 2 or "Stockfish" in msg or "Bereich" in msg
                     else f"Übersprungen ({self.consecutive_errors}): {msg}")
        finally:
            self.scan_busy.release()

    # ------------------------------------------------------------------ Ein Scan
    def _frame_step(self):
        img = self._grab_board()
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
        with self.state_lock:
            if (self._last_obs is not None and self._last_thumb is not None
                    and int(np.abs(thumb - self._last_thumb).max()) <= 5):
                obs = self._last_obs                 # Bild unverändert -> keine neue Erkennung nötig
            else:
                obs = self.vision.observe(img)
                self._last_obs, self._last_thumb = obs, thumb
            return self.session.step(obs, self.settings.get("orientation", "auto"))

    def _scan_step(self):
        if self.settings.get("auto") and self._auto_tick():
            return
        if not self.vision.ready:
            raise RuntimeError("Noch keine Muster gelernt (Auto-Einrichtung oder ② Muster lernen).")
        if not self.board_rect:
            raise RuntimeError("Brettbereich fehlt.")
        res = self._frame_step()
        tries = 0
        while res["kind"] in ("pending", "syncing") and tries < 14:      # schnelle Bestätigung
            time.sleep(0.03)
            res = self._frame_step()
            tries += 1
        kind = res["kind"]
        tracker = self.session.tracker
        if kind in ("unsynced", "unclear", "syncing"):
            self._lost_count += 1
        elif kind in ("same", "moved", "newgame", "resynced"):
            self._lost_count = 0

        if kind in ("moved", "newgame", "resynced"):
            self._abort_analysis()
            self.need_analysis = True
            self._clear_best()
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
                self._clear_best()
                self._show_tracker_board()
                self.ui(lambda: (self.best_san.set("—"), self.best_move_label.set("Gegner ist am Zug"),
                                 self.best_text.set("")))
                if kind != "moved":
                    self.say("Warte auf Gegnerzug …")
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
        self._request_analysis(board.copy(), tracker.flipped, my_color, key)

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
            self.ui(lambda: (self._draw_board(b, fl, bm), self.fen.set(b.fen()), self._update_moves(b),
                             self.detected_side.set("Du spielst Schwarz (oben: Weiß)" if fl else "Du spielst Weiß")))

    def _update_turn_label(self, board, my_color):
        t = "Weiß" if board.turn == chess.WHITE else "Schwarz"
        who = "du" if board.turn == my_color else "Gegner"
        txt = f"Am Zug: {t} ({who})"
        if txt != self._last_turn_txt:
            self._last_turn_txt = txt
            self.ui(lambda s=txt: self.turn_text.set(s))

    def _show_game_over(self, board):
        res = board.result(claim_draw=False)
        if board.is_checkmate():
            txt = "Schachmatt – " + ("Schwarz" if board.turn == chess.WHITE else "Weiß") + " gewinnt"
        elif board.is_stalemate():
            txt = "Patt"
        else:
            txt = f"Partie beendet ({res})"
        self._clear_best()
        b, fl = board.copy(), self.session.tracker.flipped
        self.ui(lambda: (self._draw_board(b, fl, None), self.best_san.set("—"), self.best_move_label.set(txt), self.best_text.set("")))

    def _draw_board(self, board, flipped, best_move):
        c = self.board_canvas
        c.delete("all")
        size = min(c.winfo_width(), c.winfo_height(), self.board_size)
        sq = size / 8.0
        # Match the cool blue tournament-board reference while preserving clear coordinates.
        light, dark = "#e3ebf4", "#60809f"
        hl_from, hl_to = "#a7c4dc", "#81a9ca"
        from_rc = to_rc = None
        if best_move is not None:
            from_rc = sq_to_img(best_move.from_square, flipped)
            to_rc = sq_to_img(best_move.to_square, flipped)
        label_font = (FONT, max(8, int(sq * 0.15)), "bold")
        for r in range(8):
            for col in range(8):
                x0, y0 = col * sq, r * sq
                # Match the reference: the upper-left a8 square is light blue.
                is_light = (r + col) % 2 == 0
                color = light if is_light else dark
                if (r, col) == from_rc:
                    color = hl_from
                elif (r, col) == to_rc:
                    color = hl_to
                c.create_rectangle(x0, y0, x0 + sq + 0.5, y0 + sq + 0.5, fill=color, outline="")
                tc = dark if is_light else light
                if col == 0:
                    c.create_text(x0 + 5, y0 + 4, anchor="nw",
                                  text=str(chess.square_rank(img_to_sq(r, 0, flipped)) + 1),
                                  fill=tc, font=label_font)
                if r == 7:
                    c.create_text(x0 + sq - 5, y0 + sq - 4, anchor="se",
                                  text="abcdefgh"[chess.square_file(img_to_sq(7, col, flipped))],
                                  fill=tc, font=label_font)
                if board is None:
                    continue
                piece = board.piece_at(img_to_sq(r, col, flipped))
                if piece:
                    sym = piece.symbol()
                    piece_size = int(sq * 0.94)
                    key = (sym, piece_size)
                    if key not in self._piece_photo_cache:
                        sprite = self._piece_cache.get(sym)
                        if sprite is not None:
                            resized = sprite.resize((piece_size, piece_size), Image.Resampling.LANCZOS)
                            self._piece_photo_cache[key] = ImageTk.PhotoImage(resized, master=self.root)
                    photo = self._piece_photo_cache.get(key)
                    if photo is not None:
                        c.create_image(x0 + sq / 2, y0 + sq / 2, image=photo, anchor="center")
                    else:
                        c.create_text(x0 + sq / 2, y0 + sq / 2, text=sym.upper(),
                                      font=(FONT, int(sq * 0.55), "bold"), fill=FG)
        if from_rc and to_rc:
            fx, fy = from_rc[1] * sq + sq / 2, from_rc[0] * sq + sq / 2
            tx, ty = to_rc[1] * sq + sq / 2, to_rc[0] * sq + sq / 2
            c.create_line(fx, fy, tx, ty, arrow=tk.LAST, arrowshape=(sq * 0.27, sq * 0.32, sq * 0.13),
                          width=sq * 0.095, fill="#397eaa", capstyle=tk.ROUND)

    def draw_bar(self, adv, side_is_white=True):
        self._bar_adv, self._bar_white = adv, side_is_white
        c = self.bar
        c.delete("all")
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        frac = 0.5 + max(-1.0, min(1.0, adv)) / 2        # Anteil "ich" (unten)
        split = int(h * (1 - frac))
        c.create_rectangle(0, 0, w, h, fill="#283744", outline="")
        c.create_rectangle(0, split, w, h, fill=ACCENT, outline="")
        c.create_line(0, h // 2, w, h // 2, fill=BG, width=2)
        c.create_text(w / 2, h - 10, text="YOU", fill="#ffffff", font=(FONT, 7, "bold"))
        c.create_text(w / 2, 10, text="OPP", fill="#dce5ec", font=(FONT, 7, "bold"))

    # ------------------------------------------------------------------ Engine
    def _close_engine(self):
        self._abort_analysis()
        with self.engine_lock:
            try:
                if self.engine:
                    self.engine.quit()
            except Exception:
                pass
            self.engine = None
            self._engine_cfg_key = None
            self._an_cache = {}

    def _ensure_engine(self, path=None):
        if self.engine is not None:
            return
        path = path or self.settings.get("engine_path", "")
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

    def _abort_analysis(self):
        self._an_gen += 1
        self._an_key_running = None
        a = self._cur_an
        if a is not None:
            try:
                a.stop()
            except Exception:
                pass

    def _request_analysis(self, board, flipped, my_color, key):
        self._abort_analysis()
        gen = self._an_gen
        self._an_key_running = key
        self.need_analysis = False
        threading.Thread(target=self._analysis_worker, args=(gen, board, flipped, my_color, key, dict(self.settings)),
                         daemon=True).start()

    def _analysis_worker(self, gen, board, flipped, my_color, key, settings):
        try:
            with self.engine_lock:
                if gen != self._an_gen:
                    return
                result = self._engine_think(board, my_color, settings, gen)
            if result is None or gen != self._an_gen:
                return
            self._an_cache = {key: result}
            self._publish(result, board, flipped, my_color, key)
        except Exception as e:
            if gen == self._an_gen:
                self._an_key_running = None
                self.need_analysis = True
                self._an_block_until = time.time() + 2.0
                msg = str(e) or e.__class__.__name__
                if not isinstance(e, RuntimeError):
                    traceback.print_exc()
                self.say(f"Fehler: {msg}")

    def _engine_think(self, board, my_color, settings, gen):
        use_limit, uci_elo, depth, tlim = elo_params(settings.get("elo", "1500 (Mittel)"))
        self._ensure_engine(settings.get("engine_path", ""))
        self._configure_strength(use_limit, uci_elo)
        kw = {}
        if depth is not None:
            kw["depth"] = depth
        if tlim is not None:
            kw["time"] = tlim
        try:
            with self.engine.analysis(board, chess.engine.Limit(**kw), info=chess.engine.INFO_ALL) as an:
                self._cur_an = an
                if gen != self._an_gen:
                    an.stop()
                best = an.wait()
                info = dict(an.info)
            self._cur_an = None
            if gen != self._an_gen:
                return None
            pv = list(info.get("pv") or [])
            move = best.move if best and best.move else (pv[0] if pv else None)
            reply = None
            if settings.get("reply", True) and move is not None:
                if len(pv) > 1 and pv[0] == move:
                    reply = pv[1]
                else:                                   # gewählter Zug weicht von der Hauptlinie ab -> Antwort extra berechnen
                    after = board.copy()
                    after.push(move)
                    if not after.is_game_over():
                        info2 = self.engine.analyse(after, chess.engine.Limit(depth=10, time=0.12))
                        pv2 = info2.get("pv") or []
                        reply = pv2[0] if pv2 else None
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
            self.engine = None
            self._engine_cfg_key = None
            self._cur_an = None
            raise RuntimeError("Stockfish wurde beendet – wird beim nächsten Scan neu gestartet.")
        if gen != self._an_gen:
            return None
        score = info.get("score")
        if score is not None:
            sc = score.pov(my_color)
            if sc.is_mate():
                m = sc.mate()
                val = f"Matt in {m}" if m and m > 0 else f"Matt gegen dich in {abs(m or 0)}"
                bar = 1.0 if (m and m > 0) else -1.0
            else:
                cp = sc.score(mate_score=10000) or 0
                val = f"{cp / 100.0:+.2f}"
                bar = max(-1.0, min(1.0, cp / 800.0))
        else:
            val, bar = "?", 0.0
        line = pv[:10] if (move is not None and pv and pv[0] == move) else ([move] if move is not None else [])
        tmp, sans = board.copy(), []
        for mv in line:
            try:
                sans.append(tmp.san(mv))
                tmp.push(mv)
            except Exception:
                break
        pv_text = " ".join(sans)
        if move is not None and pv and pv[0] != move:
            alt, alt_sans = board.copy(), []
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
            who = "dich" if board.turn == my_color else "den Gegner"
            big = f"{glyph} {board.san(move)}".strip()
            cap = (f"Bester Zug für {who} · {chess.square_name(move.from_square)} → "
                   f"{chess.square_name(move.to_square)}")
        else:
            big, cap = "—", "Kein Zug verfügbar"
        return dict(move=move, reply=reply, val=val, bar=bar, big=big, cap=cap, pv_text=pv_text,
                    elo=settings.get("elo", "").split()[0], side_white=my_color == chess.WHITE)

    def _publish(self, r, board, flipped, my_color, key):
        """Ergebnis anzeigen. Zug und Antwort werden gemeinsam (atomar) gesetzt -> kein Flackern."""
        self.analyzed_key = key
        self.need_analysis = False
        self._an_key_running = None
        if r["move"] is not None and self.board_rect and self.settings.get("overlay"):
            try:
                self.overlay.prepare(min(self.board_rect[2], self.board_rect[3]), flipped, r["move"], r["reply"] if self.settings.get("reply", True) else None)
            except Exception:
                pass
        self._best = (r["move"], r["reply"]) if r["move"] is not None else None
        fen = board.fen()
        side_name = "Weiß" if r["side_white"] else "Schwarz"
        mine = board.turn == my_color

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
            self.status.set("Analyse aktuell." if mine else "Analyse für die Gegenseite (Option 'Nur wenn ich am Zug bin' aus).")
            self._refresh_overlay()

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
        self._abort_analysis()
        self.overlay.destroy()
        try:
            if self.engine:
                self.engine.quit()
        except Exception:
            pass
        self.root.destroy()

def main():
    root = tk.Tk()
    app = Analyzer(root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


if __name__ == "__main__":
    main()
