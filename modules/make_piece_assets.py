from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import sys

source = Path(sys.argv[1])
target = Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
image = Image.open(source).convert("RGB")
origin, cell = 4, 124
# In the reference, a8/h8 are light blue squares.
colors = {"light": np.array((227, 234, 242), dtype=np.float32),
          "dark": np.array((95, 127, 160), dtype=np.float32)}
back = "RNBQKBNR"

for rank, row in ((8, back.lower()), (7, "pppppppp"), (2, "PPPPPPPP"), (1, back)):
    r = 8 - rank
    for col, symbol in enumerate(row):
        x0, y0 = origin + col * cell, origin + r * cell
        rgb = np.asarray(image.crop((x0, y0, x0 + cell, y0 + cell)), dtype=np.float32)
        # The reference board squares are dark blue on (r+col) even parity,
        # but we need the _piece silhouette_ against a neutral transparent background.
        # So we subtract BOTH square colors to isolate the piece, then composite
        # over transparent instead of baking any square color in.
        base = colors["light" if (r + col) % 2 == 0 else "dark"]
        delta = np.sqrt(((rgb - base) ** 2).sum(axis=2))

        # Keep only the largest connected foreground object. This removes the rank/file
        # labels at the square edges and leaves the original piece silhouette intact.
        binary = (delta > 22).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        alpha = np.zeros((cell, cell), dtype=np.uint8)
        if count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            component = (labels == largest).astype(np.uint8)
            component = cv2.dilate(component, np.ones((3, 3), np.uint8), iterations=1)
            # Preserve antialiased original edges, but make the board itself transparent.
            alpha = (np.clip((delta - 8) * 12, 0, 255) * component).astype(np.uint8)

        # Unblend the original board color from antialiased edge/shadow pixels.
        # Keeping the source RGB here would make the shadow carry the old square
        # color when the sprite is rendered on the opposite square color.
        base_rgb = base.reshape(1, 1, 3)
        alpha_f = alpha.astype(np.float32) / 255.0
        safe_alpha = np.maximum(alpha_f, 1.0 / 255.0)
        unblended = (rgb - base_rgb * (1.0 - alpha_f[:, :, None])) / safe_alpha[:, :, None]
        piece_rgb = np.clip(unblended, 0, 255)
        # The reference pieces are monochrome. Desaturating the extracted pixels
        # removes the last blue cast from antialiased shadows and outlines.
        luminance = (0.299 * piece_rgb[:, :, 0] +
                     0.587 * piece_rgb[:, :, 1] +
                     0.114 * piece_rgb[:, :, 2])
        piece_rgb = np.repeat(luminance[:, :, None], 3, axis=2)
        piece_rgb[alpha == 0] = 0

        rgba = np.dstack([piece_rgb.astype(np.uint8), alpha])
        out = Image.fromarray(rgba, mode="RGBA")
        side = "w" if symbol.isupper() else "b"
        out.save(target / f"{side}_{symbol.lower()}.png", optimize=True)

print(f"Wrote 12 fixed-square piece sprites to {target}")
