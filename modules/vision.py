# -*- coding: utf-8 -*-
"""Felderkennung, Merkmals-Extraktion und Grundstellungs-Check."""
import math
import numpy as np
import cv2
import chess
from PIL import Image, ImageDraw

BOARD_PX = 640
CELL_PX = BOARD_PX // 8
N = 64
SYMS = "PNBRQKpnbrqk"
SYM_IDX = {s: i for i, s in enumerate(SYMS)}
UNICODE_PIECES = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}

CORE = (slice(20, 47), slice(27, 38))
COLOR_GAIN = 8.0
STRUCT_SIGMA = 1.8
LUMA_GAIN = 3.0
FILL_WIN = (slice(14, 54), slice(16, 48))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _make_window():
    ax = np.linspace(-1.0, 1.0, N, dtype=np.float32)
    w1 = 0.15 + 0.85 * np.clip((1.0 - np.abs(ax)) / 0.45, 0.0, 1.0)
    return np.outer(w1, w1).astype(np.float32)


WINDOW = _make_window()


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


SQ_TO_CELL = {
    False: np.array([sq_to_img(s, False)[0] * 8 + sq_to_img(s, False)[1] for s in range(64)]),
    True: np.array([sq_to_img(s, True)[0] * 8 + sq_to_img(s, True)[1] for s in range(64)]),
}


def piece_art(symbol, size):
    """Rendert ein klares Staunton-Symbol als RGBA-Bild."""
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

    d.rounded_rectangle((int(.19 * s), int(.78 * s), int(.81 * s), int(.88 * s)),
                          radius=int(.035 * s), fill=shade, outline=ink, width=max(2, int(.035 * s)))
    d.rounded_rectangle((int(.16 * s), int(.84 * s), int(.84 * s), int(.92 * s)),
                          radius=int(.035 * s), fill=fill, outline=ink, width=max(2, int(.035 * s)))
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
            ell((x - r, y - r, x + r, y + r), width=3)
    elif kind == "K":
        poly([(24, 75), (28, 49), (39, 40), (36, 31), (45, 26), (50, 35), (55, 26), (64, 31), (61, 40), (72, 49), (76, 75)])
        line([(50, 5), (50, 26)], width=5)
        line([(40, 15), (60, 15)], width=5)
        ell((43, 46, 48, 51), color=ink, width=1)
        ell((52, 46, 57, 51), color=ink, width=1)

    line([(30, 80), (70, 80)], color=(255, 255, 255, 120) if white else (110, 112, 114, 120), width=2)
    return image.resize((max(16, int(size)), max(16, int(size))), Image.Resampling.LANCZOS)


class Obs:
    """Beobachtung eines Brettbildes (alle Arrays in Bild-Reihenfolge: Zeile*8+Spalte)."""
    __slots__ = ("occ", "pwhite", "scores", "ratio", "simmax", "luma")

    def __init__(self, occ, pwhite, scores, ratio, simmax, luma):
        self.occ, self.pwhite, self.scores = occ, pwhite, scores
        self.ratio, self.simmax, self.luma = ratio, simmax, luma


class BoardVision:
    def __init__(self):
        self.ready = False
        self.T = None
        self.G = None
        self.T_fill = None
        self.T_sym = None
        self.n_min = 1.0
        self.e_ref = 1.0
        self.e_thr = 0.2
        self.luma_thr = 128.0
        self.luma_scale = 30.0
        self.sim_gate = 0.35
        self.e_sym = np.full(12, 0.4)
        self.flipped_learned = False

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
    def features(cell):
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
        ring = np.concatenate([cell[:4].reshape(-1, 3), cell[-4:].reshape(-1, 3),
                               cell[:, :4].reshape(-1, 3), cell[:, -4:].reshape(-1, 3)])
        bgc = np.median(ring, axis=0).astype(np.float32)
        dist = np.sqrt(((cell.astype(np.float32) - bgc) ** 2).sum(axis=2))
        sel = (mag[FILL_WIN] < 6.0) & (dist[FILL_WIN] > 30.0)
        fill = float(np.median(gray[FILL_WIN][sel])) if int(sel.sum()) >= 25 else float("nan")
        return vec, energy, luma, gv, fill

    def learn(self, img):
        cells = self.cells(img)
        feats = [self.features(c) for c in cells]
        lumas = np.array([f[2] for f in feats]).reshape(8, 8)
        top = float(np.median(lumas[[0, 1]]))
        bot = float(np.median(lumas[[6, 7]]))
        if abs(top - bot) < 35:
            raise ValueError("Weiße und schwarze Figuren lassen sich nicht unterscheiden – "
                             "ist das Brett wirklich in der Grundstellung und der Ausschnitt korrekt?")
        flipped = top > bot
        start = chess.Board()
        labels = [
            (start.piece_at(img_to_sq(r, c, flipped)).symbol()
             if start.piece_at(img_to_sq(r, c, flipped)) else None)
            for r in range(8) for c in range(8)
        ]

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

        loo = []
        for i in range(len(self.T)):
            mask = (self.T_sym == self.T_sym[i])
            mask[i] = False
            if mask.any():
                loo.append(float((self.T[mask] @ self.T[i]).max()))
        self.sim_gate = float(np.clip(0.7 * np.median(loo), 0.3, 0.65)) if loo else 0.5
        self.flipped_learned = flipped
        self.ready = True

        obs = self.observe(img)
        pieces_ok = empty_ok = 0
        for i in range(64):
            lab = labels[i]
            if lab is None:
                empty_ok += int(obs.occ[i] < 0.5)
            else:
                pred = SYMS[int(np.argmax(obs.scores[i]))]
                pieces_ok += int(obs.occ[i] >= 0.5 and pred == lab)
        return flipped, dict(
            pieces_ok=pieces_ok, empty_ok=empty_ok, wm=wm, bm=bm,
            e_ratio_empty_max=emax, e_ratio_piece_min=pmin,
            e_thr=self.e_thr, sim_gate=self.sim_gate,
        )

    def observe(self, img):
        if not self.ready:
            raise RuntimeError("Noch keine Muster gelernt.")
        cells = self.cells(img)
        feats = [self.features(c) for c in cells]
        V = np.array([f[0] for f in feats], np.float32)
        energy = np.array([f[1] for f in feats], np.float32)
        luma = np.array([f[2] for f in feats], np.float32)
        norms = np.linalg.norm(V, axis=1)
        sims = (V @ self.T.T) / np.maximum(norms, self.n_min)[:, None]
        sim_sym = np.full((64, 12), -1.0, np.float32)
        for k in range(12):
            m = self.T_sym == k
            if m.any():
                sim_sym[:, k] = sims[:, m].max(axis=1)
        simmax = sim_sym.max(axis=1)
        ratio = energy / self.e_ref
        thr = np.clip(0.5 * self.e_sym[sim_sym.argmax(axis=1)], 0.06, 0.35)
        occ = (_sigmoid(np.log((ratio + 1e-6) / thr) / 0.3) * _sigmoid((simmax - self.sim_gate) / 0.06)).astype(np.float32)
        Vg = np.array([f[3] for f in feats], np.float32)
        gc = Vg @ self.G.T
        g_sym = np.full((64, 12), -1.0, np.float32)
        for k in range(12):
            m = self.T_sym == k
            if m.any():
                g_sym[:, k] = gc[:, m].max(axis=1)
        dcol = g_sym[:, :6] - g_sym[:, 6:]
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
        pw_t = _sigmoid(dcol * COLOR_GAIN + dl * LUMA_GAIN)
        best_t = np.maximum(sim_sym[:, :6], sim_sym[:, 6:]).argmax(axis=1)
        pwhite = np.clip(pw_t[np.arange(64), best_t], 0.02, 0.98).astype(np.float32)
        scores = sim_sym + 0.35 * np.concatenate([2 * pw_t - 1, 1 - 2 * pw_t], axis=1)
        return Obs(occ, pwhite, scores.astype(np.float32), ratio, simmax, luma)

    def to_arrays(self):
        return dict(
            T=self.T, G=self.G, T_fill=self.T_fill, T_sym=self.T_sym,
            params=np.array([
                self.n_min, self.e_ref, self.e_thr, self.luma_thr,
                self.luma_scale, self.sim_gate, float(self.flipped_learned),
            ], np.float64),
            e_sym=np.asarray(self.e_sym, np.float64),
        )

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


def looks_like_start(img):
    cells = BoardVision.cells(img)
    feats = [BoardVision.features(c) for c in cells]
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
    agree = (luma[[0, 1]] > mid).sum() + (~(luma[[6, 7]] > mid)).sum() if top > bot else (~(luma[[0, 1]] > mid)).sum() + (luma[[6, 7]] > mid).sum()
    if agree < 30:
        info["why"] = "Farben je Seite uneinheitlich"
        return False, info
    sims = [float((v @ v.T).sum() - 8) / 56 for r in (1, 6) for v in (vec[r],)]
    for r in (0, 7):
        for a, b in ((0, 7), (1, 6), (2, 5)):
            sims.append(float(vec[r, a] @ vec[r, b]))
    info.update(min_sim=min(sims), mean_sim=float(np.mean(sims)))
    if min(sims) < 0.6 or np.mean(sims) < 0.8:
        info["why"] = "Figuren sehen nicht wie die Grundstellung aus"
        return False, info
    info["ok"] = True
    return True, info