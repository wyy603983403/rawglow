"""Put darktable's default render and RawGlow's master side by side as one JPEG."""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

HEIGHT = 1400
GAP = 16


def load_master(path: Path) -> Image.Image:
    rgb = tifffile.imread(path)
    if rgb.dtype == np.uint16:
        rgb = (rgb.astype(np.float32) / 257.0).round().astype(np.uint8)
    return Image.fromarray(rgb[..., :3])


def fit(image: Image.Image) -> Image.Image:
    width = round(image.width * HEIGHT / image.height)
    return image.resize((width, HEIGHT), Image.Resampling.LANCZOS)


def main(before: str, master: str, out: str) -> None:
    left, right = fit(Image.open(before).convert("RGB")), fit(load_master(Path(master)))
    sheet = Image.new("RGB", (left.width + GAP + right.width, HEIGHT), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width + GAP, 0))
    sheet.save(out, quality=88, optimize=True, progressive=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
