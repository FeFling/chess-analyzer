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
CONFIG = os.path.join(APP_DIR, "config.json")
TEMPLATES = os.path.join(APP_DIR, "templates.npz")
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


# ====================================================================== Design / Widgets
BG, PANEL, PANEL2, BORDER = "#0d1117", "#161b22", "#1f2630", "#2b3440"
FG, MUTED = "#e6edf3", "#8b949e"
ACCENT, ACCENT_H = "#2fb457", "#3ccb68"
DANGER, WARN, BLUE = "#f85149", "#d29922", "#58a6ff"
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


class BoardOverlay:
    """Transparenter, klick-durchlässiger Pfeil-Overlay direkt über dem Brett (Windows)."""
    KEY = "#010203"

    def __init__(self, root):
        self.root, self.win, self.cv = root, None, None
        self.excluded = False       # Fenster ist von Bildschirmaufnahmen ausgenommen
        self.visible = False
        self._suspended = False
        self._key = None

    @staticmethod
    def supported():
        return sys.platform == "win32" or bool(os.environ.get("CHESS_OVERLAY_FORCE"))

    def _create(self):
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

    def _native(self):
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.GetAncestor.argtypes, u.GetAncestor.restype = [wintypes.HWND, ctypes.c_uint], wintypes.HWND
            u.GetWindowLongW.argtypes, u.GetWindowLongW.restype = [wintypes.HWND, ctypes.c_int], ctypes.c_long
            u.SetWindowLongW.argtypes, u.SetWindowLongW.restype = [wintypes.HWND, ctypes.c_int, ctypes.c_long], ctypes.c_long
            u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wintypes.HWND, wintypes.DWORD], wintypes.BOOL
            u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            hwnd = u.GetAncestor(self.win.winfo_id(), 2) or self.win.winfo_id()
            ex = u.GetWindowLongW(hwnd, -20)
            # LAYERED | TRANSPARENT (klick-durchlässig) | TOOLWINDOW (nicht in Taskleiste) | NOACTIVATE
            u.SetWindowLongW(hwnd, -20, ex | 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000)
            u.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0037)
            # aus Screenshots/Bildschirmaufnahmen ausnehmen (Windows 10 ab 2004) -> Erkennung sieht den Pfeil nicht
            self.excluded = bool(u.SetWindowDisplayAffinity(hwnd, 0x11))
        except Exception:
            traceback.print_exc()

    def show(self, rect, flipped, move, reply=None):
        key = (rect, flipped, move.uci(), reply.uci() if reply else None)
        if self.win is None:
            self._create()
            first = True
        else:
            first = False
        if self.visible and key == self._key and not first:
            return
        x, y, w, h = rect
        self.win.geometry(f"{w}x{h}+{x}+{y}")
        if first or not self.visible:
            self.win.deiconify()
            self.win.update_idletasks()
            if first:
                self._native()
        self.visible, self._suspended = True, False
        self._draw(w, flipped, move, reply)
        self._key = key
        try:
            self.win.attributes("-topmost", True)
            self.win.lift()
        except tk.TclError:
            pass

    def _draw(self, size, flipped, move, reply):
        cv, sq = self.cv, size / 8.0
        cv.delete("all")

        def cell(s):
            r, c = sq_to_img(s, flipped)
            return c, r

        def center(s):
            c, r = cell(s)
            return (c + 0.5) * sq, (r + 0.5) * sq

        def arrow(a, b, color, width, outline, dash=None):
            x1, y1 = center(a)
            x2, y2 = center(b)
            L = math.hypot(x2 - x1, y2 - y1) or 1.0
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            sx, sy = x1 + ux * sq * 0.30, y1 + uy * sq * 0.30
            ex, ey = x2 - ux * sq * 0.10, y2 - uy * sq * 0.10
            for col, wd, grow in ((outline, width + sq * 0.07, sq * 0.04), (color, width, 0)):
                cv.create_line(sx, sy, ex, ey, fill=col, width=wd, arrow=tk.LAST, capstyle=tk.ROUND,
                               arrowshape=(sq * 0.34 + grow, sq * 0.40 + grow, sq * 0.19 + grow),
                               dash=dash if col == color else None)

        for s, wd in ((move.from_square, 3), (move.to_square, 5)):
            c, r = cell(s)
            cv.create_rectangle(c * sq + 3, r * sq + 3, (c + 1) * sq - 3, (r + 1) * sq - 3, outline="#06210f", width=wd + 3)
            cv.create_rectangle(c * sq + 3, r * sq + 3, (c + 1) * sq - 3, (r + 1) * sq - 3, outline="#1ed760", width=wd)
        if reply is not None:
            arrow(reply.from_square, reply.to_square, "#ff9f1a", sq * 0.09, "#3a2200", dash=(10, 6))
        arrow(move.from_square, move.to_square, "#1ed760", sq * 0.17, "#06210f")

    def hide(self):
        if self.win is not None and self.visible:
            self.win.withdraw()
        self.visible = self._suspended = False
        self._key = None

    def hide_temp(self):
        if self.win is not None and self.visible and not self._suspended:
            self.win.withdraw()
            self._suspended = True

    def show_temp(self):
        if self.win is not None and self.visible and self._suspended:
            self.win.deiconify()
            self._suspended = False

    def destroy(self):
        try:
            if self.win is not None:
                self.win.destroy()
        except Exception:
            pass


# ====================================================================== Anwendung
class Analyzer:
    def __init__(self, root):
        self.root = root
        root.title("Chess AI Analyzer")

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
        self._clear_best()
        self.consecutive_errors = 0
        self._engine_cfg_key = None
        self.last_reply_move = None
        self.overlay = BoardOverlay(root)

        self.engine_path = tk.StringVar()
        self.orientation_mode = tk.StringVar(value="auto")
        self.detected_side = tk.StringVar(value="unbekannt")
        self.status = StatusVar("Brettbereich auswählen und im Startbild '2. Aktuelles Brett als Muster lernen' klicken.")
        self.eval_text = tk.StringVar(value="")
        self.eval_val = tk.StringVar(value="—")
        self.best_text = tk.StringVar(value="")
        self.best_san = tk.StringVar(value="—")
        self.best_move_label = tk.StringVar(value="Noch keine Analyse")
        self.engine_disp = tk.StringVar(value="nicht ausgewählt")
        self.overlay_on = tk.BooleanVar(value=False)
        self.show_reply = tk.BooleanVar(value=True)
        self.turn_text = tk.StringVar(value="")
        self.fen = tk.StringVar(value="—")
        self.elo_mode = tk.StringVar(value="1500 (Mittel)")
        self.interval = tk.DoubleVar(value=1.0)
        self.wait_opponent_move = tk.BooleanVar(value=True)
        self.monitor_idx = tk.IntVar(value=1)

        self._load_config()
        self._ui()
        root.update_idletasks()
        w, h = max(1100, root.winfo_reqwidth()), root.winfo_reqheight()
        root.geometry(f"{w}x{h}")
        root.minsize(w, h)
        self._snapshot_settings()
        self._draw_board(None, False, None)
        if not self.vision.ready:
            self.status.set("Bitte Brettbereich wählen und im Startbild '2. Aktuelles Brett als Muster lernen' klicken.")
        elif self.board_rect:
            self.status.set("Muster geladen. Brett ist vermutlich noch in Grundstellung? Sonst 'START' – die Stellung wird dann neu eingelesen.")
            self.session.reset()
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
        outer.pack(fill="both", expand=True, padx=18, pady=14)

        # ---- Kopfzeile
        top = tk.Frame(outer, bg=BG)
        top.pack(fill="x")
        self._logo = ImageTk.PhotoImage(make_app_icon(44))
        tk.Label(top, image=self._logo, bg=BG).pack(side="left")
        tt = tk.Frame(top, bg=BG)
        tt.pack(side="left", padx=12)
        tk.Label(tt, text="Chess AI Analyzer", bg=BG, fg=FG, font=(FONT, 17, "bold")).pack(anchor="w")
        tk.Label(tt, text="Live-Analyse · Partieverfolgung · Stockfish", bg=BG, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        self.run_btn = FlatButton(top, "▶  Start", self._toggle_run, kind="primary", height=40, minwidth=130, size=11)
        self.run_btn.pack(side="right")

        # ---- Statusleiste (unten, vor dem Inhalt packen, damit sie immer sichtbar bleibt)
        bottom = tk.Frame(outer, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bottom.pack(side="bottom", fill="x", pady=(12, 0))
        self.dot = tk.Canvas(bottom, width=14, height=14, bg=PANEL, highlightthickness=0, bd=0)
        self.dot.pack(side="left", padx=(14, 8), pady=10)
        self._dot_id = self.dot.create_oval(2, 2, 12, 12, fill=MUTED, outline="")
        self.status_lbl = tk.Label(bottom, text="", bg=PANEL, fg=FG, font=(FONT, 10), anchor="w", justify="left")
        self.status_lbl.pack(side="left", fill="x", expand=True, pady=8)
        bottom.bind("<Configure>", lambda e: self.status_lbl.configure(wraplength=max(300, e.width - 60)))
        self.status._cb = self._render_status

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, pady=(14, 0))

        # ---- Links: Brett
        left_card, left = self._card(body)
        left_card.pack(side="left", anchor="n")
        row = tk.Frame(left, bg=PANEL)
        row.pack()
        self.board_size = 448
        self.bar = tk.Canvas(row, width=26, height=self.board_size, bg=PANEL, highlightthickness=0, bd=0)
        self.bar.pack(side="left", padx=(0, 10))
        self.bar.bind("<Configure>", lambda e: self.draw_bar(self._bar_adv, self._bar_white))
        self._bar_adv, self._bar_white = 0.0, True
        self.board_canvas = tk.Canvas(row, width=self.board_size, height=self.board_size, bg=PANEL2,
                                      highlightthickness=0, bd=0)
        self.board_canvas.pack(side="left")
        info = tk.Frame(left, bg=PANEL)
        info.pack(fill="x", pady=(10, 0))
        tk.Label(info, textvariable=self.turn_text, bg=PANEL, fg=FG, font=(FONT, 10, "bold")).pack(side="left")
        tk.Label(info, textvariable=self.detected_side, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="right")

        # ---- Rechts
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        c1, f1 = self._card(right, "BESTER ZUG")
        c1.pack(fill="x")
        tk.Label(f1, textvariable=self.best_move_label, bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(anchor="w")
        tk.Label(f1, textvariable=self.best_san, bg=PANEL, fg=ACCENT_H, font=(FONT, 34, "bold")).pack(anchor="w", pady=(0, 2))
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

        c2, f2 = self._card(right, "EINRICHTUNG")
        c2.pack(fill="x", pady=(12, 0))
        r = tk.Frame(f2, bg=PANEL)
        r.pack(fill="x")
        FlatButton(r, "①  Brett wählen", self.select_board).pack(side="left")
        FlatButton(r, "②  Muster lernen", self.learn_current_board).pack(side="left", padx=8)
        r2 = tk.Frame(f2, bg=PANEL)
        r2.pack(fill="x", pady=(10, 0))
        FlatButton(r2, "③  Stockfish wählen", self.choose_engine).pack(side="left")
        tk.Label(r2, textvariable=self.engine_disp, bg=PANEL, fg=MUTED, font=(FONT, 9), anchor="w").pack(side="left", padx=10)

        c3, f3 = self._card(right, "EINSTELLUNGEN")
        c3.pack(fill="x", pady=(12, 0))
        g = tk.Frame(f3, bg=PANEL)
        g.pack(fill="x")
        g.columnconfigure(1, weight=1)
        tk.Label(g, text="Spielstärke", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=0, column=0, sticky="w", pady=3)
        elo_cb = ttk.Combobox(g, textvariable=self.elo_mode, values=ELO_PRESETS, state="readonly", width=28, style="Dark.TCombobox")
        elo_cb.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(10, 0), pady=3)
        elo_cb.bind("<<ComboboxSelected>>", lambda e: self._on_elo_change())
        tk.Label(g, text="Intervall (s)", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=1, column=0, sticky="w", pady=3)
        ttk.Spinbox(g, from_=0.5, to=10, increment=0.5, width=6, textvariable=self.interval, command=self._save,
                    style="Dark.TSpinbox").grid(row=1, column=1, sticky="w", padx=(10, 0), pady=3)
        tk.Label(g, text="Monitor", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=1, column=2, sticky="e", padx=(12, 0))
        ttk.Spinbox(g, from_=1, to=8, width=4, textvariable=self.monitor_idx, command=self._save,
                    style="Dark.TSpinbox").grid(row=1, column=3, sticky="e", padx=(8, 0), pady=3)
        tk.Label(g, text="Brettlage", bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=2, column=0, sticky="w", pady=3)
        ob = ttk.Combobox(g, textvariable=self.orientation_mode, values=["auto", "white", "black"], state="readonly",
                          width=10, style="Dark.TCombobox")
        ob.grid(row=2, column=1, sticky="w", padx=(10, 0), pady=3)
        ob.bind("<<ComboboxSelected>>", lambda e: self._save())
        tk.Frame(f3, bg=BORDER, height=1).pack(fill="x", pady=10)
        ToggleRow(f3, "Nur analysieren, wenn ich am Zug bin", self.wait_opponent_move, self._on_wait_change).pack(anchor="w", pady=3)
        ToggleRow(f3, "Overlay mit Pfeil auf dem Brett   (F2)", self.overlay_on, self._on_overlay_toggle).pack(anchor="w", pady=3)
        ToggleRow(f3, "Erwartete Antwort des Gegners als zweiten Pfeil", self.show_reply, self._on_overlay_toggle).pack(anchor="w", pady=3)

        r3 = tk.Frame(right, bg=BG)
        r3.pack(fill="x", pady=(12, 0))
        FlatButton(r3, "Jetzt scannen", self.scan_once, kind="ghost").pack(side="left")
        FlatButton(r3, "Stellung neu einlesen", self.reset_round, kind="ghost").pack(side="left", padx=8)
        FlatButton(r3, "Debug speichern", self.save_debug, kind="ghost").pack(side="left")

        self.engine_path.trace_add("write", lambda *a: self._update_engine_disp())
        self._update_engine_disp()
        self.root.bind("<F2>", lambda e: (self.overlay_on.set(not self.overlay_on.get()), self._on_overlay_toggle()))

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
        want = (bool(self.overlay_on.get()) and self.board_rect and self.last_best_move is not None
                and self.session.tracker.synced)
        if not want:
            if ov.visible:
                ov.hide()
            return
        try:
            mons = self._sct().monitors
            mon = mons[min(max(1, int(self.settings.get("monitor", 1))), len(mons) - 1)]
            x, y, w, h = self.board_rect
            n = min(w, h)
            reply = self.last_reply_move if self.show_reply.get() else None
            ov.show((mon["left"] + x, mon["top"] + y, n, n), self.session.tracker.flipped, self.last_best_move, reply)
        except Exception:
            traceback.print_exc()

    def _clear_best(self):
        self.last_best_move = None
        self.last_reply_move = None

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
        self._refresh_overlay()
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
                self.overlay_on.set(bool(d.get("overlay_on", False)))
                self.show_reply.set(bool(d.get("show_reply", True)))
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
            "overlay_on": bool(self.overlay_on.get()),
            "show_reply": bool(self.show_reply.get()),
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
        ov = self.overlay
        hide = ov.visible and not ov.excluded
        on_main = threading.current_thread() is threading.main_thread()
        if hide:                                   # Fallback: Overlay kurz ausblenden, damit es nicht mitgelesen wird
            if on_main:
                ov.hide_temp()
                self.root.update_idletasks()
            else:
                ev = threading.Event()
                self.ui(lambda: (ov.hide_temp(), ev.set()))
                ev.wait(1.0)
            time.sleep(0.06)
        try:
            return self._grab_raw()
        finally:
            if hide:
                if on_main:
                    ov.show_temp()
                else:
                    self.ui(ov.show_temp)

    def _grab_raw(self):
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
        self._clear_best()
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
        self._clear_best()
        self.status.set("Stellung wird beim nächsten Scan neu eingelesen (Annahme: du bist am Zug).")

    def start(self):
        if self.running:
            return
        if not self.vision.ready:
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
                self.ui(lambda: (self.best_san.set("—"), self.best_move_label.set("Gegner ist am Zug"), self.best_text.set(""), self.eval_val.set(self.eval_val.get())))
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
        self._clear_best()
        b, fl = board.copy(), self.session.tracker.flipped
        self.ui(lambda: (self._draw_board(b, fl, None), self.best_san.set("—"), self.best_move_label.set(txt), self.best_text.set("")))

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
        small = (FONT, max(7, int(sq * 0.16)), "bold")
        for r in range(8):
            for col in range(8):
                x0, y0 = col * sq, r * sq
                is_light = (r + col) % 2 == 0
                color = light if is_light else dark
                if (r, col) == from_rc:
                    color = hl_from
                elif (r, col) == to_rc:
                    color = hl_to
                c.create_rectangle(x0, y0, x0 + sq, y0 + sq, fill=color, outline="")
                tc = dark if is_light else light
                if col == 0:
                    c.create_text(x0 + 3, y0 + 2, anchor="nw", text=str(chess.square_rank(img_to_sq(r, 0, flipped)) + 1), fill=tc, font=small)
                if r == 7:
                    c.create_text(x0 + sq - 3, y0 + sq - 2, anchor="se", text="abcdefgh"[chess.square_file(img_to_sq(7, col, flipped))], fill=tc, font=small)
                if board is None:
                    continue
                piece = board.piece_at(img_to_sq(r, col, flipped))
                if piece:
                    sym = piece.symbol()
                    glyph = UNICODE_PIECES.get(sym, sym)
                    fg = "#ffffff" if sym.isupper() else "#111111"
                    oc = "#111111" if sym.isupper() else "#eeeeee"
                    font = ("Segoe UI Symbol", int(sq * 0.7))
                    c.create_text(x0 + sq / 2 + 1, y0 + sq / 2 + 1, text=glyph, font=font, fill=oc)
                    c.create_text(x0 + sq / 2, y0 + sq / 2, text=glyph, font=font, fill=fg)
        if from_rc and to_rc:
            fx, fy = from_rc[1] * sq + sq / 2, from_rc[0] * sq + sq / 2
            tx, ty = to_rc[1] * sq + sq / 2, to_rc[0] * sq + sq / 2
            c.create_line(fx, fy, tx, ty, arrow=tk.LAST, arrowshape=(sq * 0.3, sq * 0.36, sq * 0.16),
                          width=sq * 0.15, fill="#1f9d55", capstyle=tk.ROUND)

    def draw_bar(self, adv, side_is_white=True):
        self._bar_adv, self._bar_white = adv, side_is_white
        c = self.bar
        c.delete("all")
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        frac = 0.5 + max(-1.0, min(1.0, adv)) / 2        # Anteil "ich" (unten)
        split = int(h * (1 - frac))
        c.create_rectangle(0, 0, w, h, fill="#2b3440", outline="")
        c.create_rectangle(0, split, w, h, fill=ACCENT, outline="")
        c.create_line(0, h // 2, w, h // 2, fill=BG)
        c.create_text(w / 2, h - 10, text="DU", fill="#ffffff", font=(FONT, 8, "bold"))
        c.create_text(w / 2, 10, text="GEG", fill="#c9d1d9", font=(FONT, 8, "bold"))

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
            who = "dich" if board.turn == my_color else "den Gegner"
            big = f"{glyph} {board.san(move)}".strip()
            cap = (f"Bester Zug für {who} · {chess.square_name(move.from_square)} → "
                   f"{chess.square_name(move.to_square)}")
        else:
            big, cap = "—", "Kein Zug verfügbar"
        side_white = my_color == chess.WHITE
        elo_short = self.settings.get("elo", "").split()[0]
        side_name = "Weiß" if side_white else "Schwarz"
        fen = board.fen()
        reply = pv[1] if (move is not None and len(pv) > 1 and pv[0] == move) else None
        self.analyzed_key = key
        self.need_analysis = False
        self.last_best_move = move
        self.last_reply_move = reply

        def show():
            self.eval_val.set(val)
            self.eval_text.set(f"für {side_name} · Elo {elo_short}")
            self.best_san.set(big)
            self.best_move_label.set(cap)
            self.best_text.set(pv_text or "Keine Fortsetzung verfügbar")
            self.fen.set(fen)
            self.draw_bar(bar, side_white)
            self._draw_board(board, flipped, move)
            self.status.set("Analyse aktuell." if board.turn == my_color else "Analyse für die Gegenseite (Option 'Nur wenn ich am Zug bin' aus).")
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
        self.overlay.destroy()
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
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ChessAIAnalyzer.App")   # eigenes Taskleisten-Icon
    except Exception:
        pass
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
