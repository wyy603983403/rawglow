"""Put renders of one photo side by side as one JPEG.

Usage: showcase_compose.py OUT IMAGE [IMAGE ...]
Each IMAGE is a JPEG/PNG or a 16-bit sRGB TIFF master; all are scaled to one height.
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

HEIGHT = 1400
GAP = 16


def load(path: Path) -> Image.Image:
    if path.suffix.lower() in {".tif", ".tiff"}:
        rgb = tifffile.imread(path)
        if rgb.dtype == np.uint16:
            rgb = (rgb.astype(np.float32) / 257.0).round().astype(np.uint8)
        return Image.fromarray(rgb[..., :3])
    return Image.open(path).convert("RGB")


def fit(image: Image.Image) -> Image.Image:
    width = round(image.width * HEIGHT / image.height)
    return image.resize((width, HEIGHT), Image.Resampling.LANCZOS)


def main(out: str, *images: str) -> None:
    tiles = [fit(load(Path(p))) for p in images]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + GAP * (len(tiles) - 1), HEIGHT), "white")
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + GAP
    sheet.save(out, quality=88, optimize=True, progressive=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
