# -*- coding: utf-8 -*-
"""Automatische Schachbrett-Erkennung und Raster-Feinjustierung."""
import numpy as np
import cv2


def _fit_axis(profile, guess_origin, guess_size):
    prof = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (0, 0), 1.0).ravel()
    idx = np.arange(len(prof), dtype=np.float32)
    pg = guess_size / 8.0

    def score(o, p):
        pos = o[..., None] + p[..., None] * np.arange(0, 9, dtype=np.float32) - 1.0
        vals = np.interp(pos, idx, prof, left=0.0, right=0.0)
        cap = np.median(vals[..., 1:8], axis=-1, keepdims=True)
        vc = np.minimum(vals, cap)
        total = vc[..., 1:8].sum(axis=-1) + vc[..., [0, 8]].sum(axis=-1)
        return total - 1.0 * (np.abs(o - guess_origin) / pg) * cap[..., 0]

    os_ = np.arange(guess_origin - 0.16 * guess_size, guess_origin + 0.16 * guess_size, 0.5, dtype=np.float32)
    ps = np.arange(0.88 * pg, 1.12 * pg, 0.25, dtype=np.float32)
    O, P = np.meshgrid(os_, ps, indexing="ij")
    i, j = np.unravel_index(int(np.argmax(score(O, P))), O.shape)
    o, p = float(O[i, j]), float(P[i, j])

    os_ = np.arange(o - 1.0, o + 1.0, 0.05, dtype=np.float32)
    ps = np.arange(p - 0.3, p + 0.3, 0.02, dtype=np.float32)
    O, P = np.meshgrid(os_, ps, indexing="ij")
    i, j = np.unravel_index(int(np.argmax(score(O, P))), O.shape)
    o, p = float(O[i, j]), float(P[i, j])

    lines = np.interp(o + p * np.arange(1, 8) - 1.0, idx, prof, left=0.0, right=0.0)
    quality = float(np.median(lines) / (np.percentile(prof, 80) + 2.0))
    return o, p, float(np.mean(lines)), quality


def refine_board_rect(screen, rect):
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
    colprof = np.median(gx[max(0, int(ly + 0.12 * n)):max(1, int(ly + 0.88 * n)), :], axis=0)
    rowprof = np.median(gy[:, max(0, int(lx + 0.12 * n)):max(1, int(lx + 0.88 * n))], axis=1)
    ox, px, mx, qx = _fit_axis(colprof, lx, n)
    oy, py, my, qy = _fit_axis(rowprof, ly, n)
    if min(mx, my) < 5.0 or min(qx, qy) < 2.5 or abs(px - py) > 0.02 * max(px, py):
        return None
    p = 0.5 * (px + py)
    info = dict(dx=X0 + ox - x, dy=Y0 + oy - y, dsize=8 * p - n, quality=min(qx, qy))
    return int(round(X0 + ox)), int(round(Y0 + oy)), int(round(8 * p)), info


def _junction_points(gray, p=3, thr=16.0):
    g = gray.astype(np.float32)
    M = cv2.boxFilter(g, -1, (p, p), normalize=True, borderType=cv2.BORDER_REPLICATE)
    c = (p + 1) // 2
    H, W = M.shape

    def sh(dy, dx):
        return M[c + dy: H - c + dy, c + dx: W - c + dx]

    tl, tr, bl, br = sh(-c, -c), sh(-c, c - 1), sh(c - 1, -c), sh(c - 1, c - 1)
    S = np.minimum.reduce([np.abs(tl - tr), np.abs(tl - bl), np.abs(br - tr), np.abs(br - bl)])
    S = np.maximum(S - 0.5 * (np.abs(tl - br) + np.abs(tr - bl)), 0)
    peak = (S == cv2.dilate(S, np.ones((5, 5), np.uint8))) & (S > thr)
    ys, xs = np.nonzero(peak)
    return np.stack([xs + c, ys + c], axis=1).astype(np.float32), S[ys, xs]


def detect_board(screen, min_size=240, exclude=()):
    H0, W0 = screen.shape[:2]
    f = 2 if max(H0, W0) > 1000 else 1
    gray = cv2.cvtColor(np.ascontiguousarray(screen[:, :, :3]), cv2.COLOR_BGR2GRAY)
    if f > 1:
        gray = cv2.resize(gray, (W0 // f, H0 // f), interpolation=cv2.INTER_AREA)
    pts, _ = _junction_points(gray, p=3 if f > 1 else 4)
    for (ex, ey, ew, eh) in exclude:
        pts = pts[~((pts[:, 0] >= ex / f) & (pts[:, 0] <= (ex + ew) / f) &
                  (pts[:, 1] >= ey / f) & (pts[:, 1] <= (ey + eh) / f))]
    if len(pts) < 30 or len(pts) > 20000:
        return None
    if len(pts) > 4000:
        pts = pts[:4000]
    dx = pts[None, :, 0] - pts[:, None, 0]
    dy = pts[None, :, 1] - pts[:, None, 1]
    lo, hi = max(8, min_size // 8 // f), 160 // f + 20
    votes = np.zeros(hi + 2, np.float32)
    for a, b in ((np.abs(dy) <= 1.5, dx), (np.abs(dx) <= 1.5, dy)):
        m = a & (b >= lo) & (b <= hi)
        votes += np.bincount(np.round(b[m]).astype(np.int32), minlength=hi + 2)[: hi + 2]
    votes = votes + np.roll(votes, 1) + np.roll(votes, -1)
    cand = [int(i) for i in np.argsort(-votes)[:6] if votes[i] > 40]
    best = None
    occ = np.zeros(gray.shape, np.uint8)
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    ii, jj = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
    for s0 in cand:
        r = max(2, int(0.12 * s0))
        occ[:] = 0
        occ[yi, xi] = 1
        occd = cv2.dilate(occ, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        for s in (s0 - 0.5, s0, s0 + 0.5):
            ox = pts[:, 0:1] + ii.ravel()[None, :] * s
            oy = pts[:, 1:2] + jj.ravel()[None, :] * s
            ix = np.clip(np.round(ox).astype(int), 0, gray.shape[1] - 1)
            iy = np.clip(np.round(oy).astype(int), 0, gray.shape[0] - 1)
            score = ((occd[iy, ix] > 0) & (ox < gray.shape[1]) & (oy < gray.shape[0])).sum(axis=1)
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