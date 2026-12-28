"""
Schneidet die 12 Figuren-Sprites sauber aus einem Referenz-Screenshot (Grundstellung) aus.

Aufruf:  python extract_pieces.py referenz.png piece_assets

Unterschied zur alten Version:
  * Die Figur wird über ihre geschlossene schwarze Kontur freigestellt (Flood-Fill von außen) statt über den
    Farbabstand zum Feld -> keine Feldlinien/Rahmen, keine halbtransparenten Füllungen bei weißen Figuren.
  * Innen bleibt die Original-Farbe der Figur (deckend); Kantenpixel werden zu sauberem Schwarz mit Alpha.
  * Der weiche Schatten wird getrennt als schwarz mit Alpha gespeichert -> sieht auf hellen UND dunklen Feldern gleich aus.
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ORIGIN, CELL = 4, 124                                  # Raster im Referenzbild
LIGHT = np.array((227, 234, 242), np.float32)
DARK = np.array((95, 127, 160), np.float32)
INK = np.array((22, 24, 27), np.float32)               # Konturfarbe
INK_LUM = 24.0
MARGIN = 4                                             # Zellrand (Feldlinien/Antialiasing) ignorieren


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def extract_one(crop, base):
    h, w = crop.shape[:2]
    delta = np.sqrt(((crop - base) ** 2).sum(axis=2))
    lum_px, lum_base = lum(crop), float(lum(base))
    inner = np.zeros((h, w), bool)
    inner[MARGIN:h - MARGIN, MARGIN:w - MARGIN] = True

    # 1) Kontur = starker Kontrast zum Feld; kleine Lücken schließen
    strong = ((delta > 70) & inner).astype(np.uint8)
    strong = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # 2) Hintergrund = alles, was vom Zellrand aus ohne Kontur erreichbar ist (inkl. Schatten)
    n, lab = cv2.connectedComponents((strong == 0).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(border))
    sil = (~bg).astype(np.uint8)

    # 3) nur das größte Objekt behalten (entfernt Koordinaten-Beschriftung)
    cnt, lab2, stats, _ = cv2.connectedComponentsWithStats(sil, connectivity=8)
    if cnt <= 1:
        return np.zeros((h, w, 4), np.float32)
    sil = (lab2 == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

    # 4) eingeschlossene Löcher, die wie das Feld aussehen (z. B. Krone), wieder durchsichtig machen
    hole = ((sil > 0) & (delta < 12)).astype(np.uint8)
    hn, hl, hs, _ = cv2.connectedComponentsWithStats(hole, connectivity=4)
    for i in range(1, hn):
        if hs[i, cv2.CC_STAT_AREA] >= 6:
            sil[hl == i] = 0
    # die Löcher dürfen die Außenkante nicht anfressen: Außenform separat sichern
    hard = sil.astype(bool)

    # 5) Alpha: innen 1, Randband/Außenring aus der Helligkeit (Kontur = Tinte mit Alpha)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inside = cv2.erode(hard.astype(np.uint8), k3) > 0
    edge_band = hard & ~inside
    ring = (cv2.dilate(hard.astype(np.uint8), k3, iterations=2) > 0) & ~hard
    a_ink = np.clip((lum_base - lum_px) / (lum_base - INK_LUM), 0, 1)
    alpha = np.zeros((h, w), np.float32)
    alpha[inside] = 1.0
    alpha[edge_band] = np.maximum(a_ink[edge_band], 0.0)
    alpha[ring] = a_ink[ring] * 0.9
    rgb = np.where(inside[..., None], crop, INK[None, None, :]).astype(np.float32)

    # 6) weicher Schatten: schwarz mit Alpha, nur nahe an der Figur
    near = cv2.dilate(hard.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    away = cv2.dilate(hard.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) == 0
    shadow = near & away & inner & (delta < 70) & (lum_px < lum_base - 3)
    a_sh = np.clip(1.0 - lum_px / lum_base, 0, 0.55) * shadow
    take = (alpha < 1e-3) & (a_sh > 0)
    alpha[take] = a_sh[take]
    rgb[take] = 0.0
    rgb[alpha < 1e-3] = INK                                  # Farbe außerhalb der Figur: Tinte (kein heller/dunkler Saum beim Skalieren)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    return np.dstack([rgb, alpha])


def main(source, target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    image = np.asarray(Image.open(source).convert("RGB"), np.float32)
    back = "RNBQKBNR"
    samples = defaultdict(list)
    for rank, row in ((8, back.lower()), (7, "pppppppp"), (2, "PPPPPPPP"), (1, back)):
        r = 8 - rank
        for col, sym in enumerate(row):
            x0, y0 = ORIGIN + col * CELL, ORIGIN + r * CELL
            crop = image[y0:y0 + CELL, x0:x0 + CELL]
            base = LIGHT if (r + col) % 2 == 0 else DARK
            samples[sym].append(extract_one(crop, base))
    for sym, lst in samples.items():
        stack = np.stack(lst)                                   # (n, h, w, 4)
        a = stack[..., 3:4]
        wsum = np.maximum(a.sum(axis=0), 1e-6)
        rgb = (stack[..., :3] * a).sum(axis=0) / wsum            # Alpha-gewichteter Mittelwert der Farben
        alpha = np.clip(stack[..., 3].mean(axis=0), 0, 1)
        rgb = np.where(alpha[..., None] < 1e-3, INK[None, None, :], rgb)
        out = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
        side = "w" if sym.isupper() else "b"
        Image.fromarray(out, "RGBA").save(target / f"{side}_{sym.lower()}.png", optimize=True)
    print(f"12 Sprites geschrieben nach {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
