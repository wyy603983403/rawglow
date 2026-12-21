"""Research-only, brightness-conditioned local chroma noise estimation.

Not wired into look, production or Colab defaults. No face masks, reference
render, hue target or luminance changes. Single-image estimates mix signal and
noise; synthetic checks and real photographic review are not interchangeable.
"""
from __future__ import annotations

import math

import numpy as np

POLICY = "regional-multiscale-chroma-research-v2"
CENTRES = (np.arange(8, dtype=np.float32) + .5) / 8
CELL = 512
MIN_SAMPLES = 128
SAMPLE_STEP = 4
SCALES = (3, 5, 9)
LAGS = tuple(range(4, 17))


def _validate(chroma, light):
    if (not isinstance(chroma, np.ndarray) or not isinstance(light, np.ndarray)
            or light.ndim != 2 or min(light.shape) < 2
            or chroma.shape != (*light.shape, 2)
            or chroma.dtype != np.float32 or light.dtype != np.float32
            or not np.isfinite(chroma).all() or not np.isfinite(light).all()):
        raise ValueError("matching finite float32 L and HxWx2 chroma required")


def estimate_grid(chroma, light, *, cell=CELL):
    """Native multiscale residuals in overlapping windows, split by local mean L.

    Use 3/5/9px high-pass scales to include spatially correlated grain. Bound the
    estimate by native differences at 4..16px along x/y: consistent/repeated
    structure is not evidence of random noise. This is not universal texture
    separation; the lag range and low-gradient sampling remain research choices.
    All filters/samples use native pixels, never a resized photo. Sparse bins are
    zero, not filled with another region's global noise.
    Zero means no reliable evidence to smooth, not proof of a noise-free patch.
    """
    import cv2

    _validate(chroma, light)
    if type(cell) is not int or cell < 32:
        raise ValueError("integer cell >= 32 required")
    h, w = light.shape
    ys = np.linspace(0, h - 1, max(2, math.ceil((h - 1) / cell) + 1))
    xs = np.linspace(0, w - 1, max(2, math.ceil((w - 1) / cell) + 1))
    guide = cv2.boxFilter(light, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
    bands = np.minimum((np.clip(guide, 0, 1) * 8).astype(np.uint8), 7)
    variances = np.zeros((len(ys), len(xs), 8, 2), np.float32)
    counts = np.zeros(variances.shape, np.int32)
    for channel in range(2):
        p = np.ascontiguousarray(chroma[..., channel])
        mean = cv2.boxFilter(p, -1, (3, 3), borderType=cv2.BORDER_REFLECT)
        residuals = [(p - cv2.boxFilter(p, -1, (size, size), borderType=cv2.BORDER_REFLECT))
                     / np.float32(math.sqrt(1 - 1 / size ** 2)) for size in SCALES]
        padded = cv2.copyMakeBorder(p, 0, max(LAGS), 0, max(LAGS), cv2.BORDER_REFLECT)
        # Odd central derivatives of a symmetric local mean do not directly
        # select the same central residual's sign in iid Gaussian noise.
        gradient = np.abs(cv2.Sobel(mean, -1, 1, 0, ksize=3))
        gradient += np.abs(cv2.Sobel(mean, -1, 0, 1, ksize=3))
        for iy, y in enumerate(ys):
            lo, hi = max(0, round(y) - cell), min(h, round(y) + cell + 1)
            for ix, x in enumerate(xs):
                left, right = max(0, round(x) - cell), min(w, round(x) + cell + 1)
                # Subsample centres, not the original spacing of each filter.
                crop = (slice(lo + (-lo) % SAMPLE_STEP, hi, SAMPLE_STEP),
                        slice(left + (-left) % SAMPLE_STEP, right, SAMPLE_STEP))
                b, g = bands[crop], gradient[crop]
                for band in range(8):
                    selected = b == band
                    if np.count_nonzero(selected) < 2 * MIN_SAMPLES:
                        continue
                    selected &= g <= np.median(g[selected])
                    count = int(selected.sum())
                    counts[iy, ix, band, channel] = count
                    if count >= MIN_SAMPLES:
                        def mad(values):
                            return 1.4826 * float(np.median(np.abs(values - np.median(values))))

                        sigma = max(mad(plane[crop][selected]) for plane in residuals)
                        sy, sx = np.nonzero(selected)
                        sy, sx = sy * SAMPLE_STEP + crop[0].start, sx * SAMPLE_STEP + crop[1].start
                        centre = p[sy, sx]
                        for lag in LAGS:
                            for dy, dx in ((lag, 0), (0, lag)):
                                values = (padded[sy + dy, sx + dx] - centre) / np.float32(math.sqrt(2))
                                sigma = min(sigma, mad(values))
                        if sigma >= 1e-6:
                            variances[iy, ix, band, channel] = sigma * sigma
    return guide, variances, counts


def _field(guide, variances, top, bottom):
    """Trilinear variance interpolation: image x/y and mean lightness.

    Only the tiny noise grid is interpolated; image pixels are never resized.
    The same full-image coordinates are used for every strip size.
    """
    h, w = guide.shape
    gy, gx = variances.shape[:2]
    yy = np.arange(top, bottom, dtype=np.float64) * (gy - 1) / (h - 1)
    xx = np.arange(w, dtype=np.float64) * (gx - 1) / (w - 1)
    y0, x0 = np.minimum(yy.astype(int), gy - 2), np.minimum(xx.astype(int), gx - 2)
    wy, wx = (yy - y0).astype(np.float32)[:, None], (xx - x0).astype(np.float32)[None, :]
    level = np.clip(guide[top:bottom] * 8 - .5, 0, 7)
    b0 = np.minimum(level.astype(int), 6)
    wb = level - b0
    result = np.zeros((*level.shape, 2), np.float32)
    for dy in range(2):
        for dx in range(2):
            spatial = (wy if dy else 1 - wy) * (wx if dx else 1 - wx)
            for db in range(2):
                values = variances[(y0 + dy)[:, None], (x0 + dx)[None, :], b0 + db]
                result += values * (spatial * (wb if db else 1 - wb))[..., None]
    return np.sqrt(np.maximum(result, 0))


def denoise_regional(chroma, light, sigma_px, threshold, *, cell=CELL, strip_rows=256):
    """Return new chroma and audit; leave both caller arrays unchanged.

    Keep the legacy Gaussian/difference threshold rule, replacing global sigma
    with a smooth spatial/brightness field. A noise-free component's zero sigma
    disables its correction explicitly. No hidden global fallback or clipping.
    """
    import cv2

    _validate(chroma, light)
    if any(isinstance(x, bool) or not isinstance(x, (float, int))
           or not math.isfinite(x) or x < 0 for x in (sigma_px, threshold)):
        raise ValueError("finite nonnegative radius and threshold required")
    if type(strip_rows) is not int or strip_rows < 1:
        raise ValueError("positive integer strip_rows required")
    if type(cell) is not int or cell < 32:
        raise ValueError("integer cell >= 32 required")
    audit = {"policy": POLICY, "cell": cell, "minimum_samples": MIN_SAMPLES,
             "sample_step": SAMPLE_STEP, "native_highpass_sizes": list(SCALES),
             "native_repeat_lags": list(LAGS),
             "lightness_centres": CENTRES.tolist(), "sigma_px": float(sigma_px),
             "threshold": float(threshold), "quality_approved": False}
    output = chroma.copy()
    if sigma_px < .5 or threshold == 0:
        return output, {**audit, "disabled": True, "mean_absolute_change": 0.}
    guide, variance, counts = estimate_grid(chroma, light, cell=cell)
    # Match OpenCV's full-image legacy blur once; interpolation is strip-local.
    blurred = cv2.GaussianBlur(chroma, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    total = 0.
    max_change = 0.
    for top in range(0, light.shape[0], strip_rows):
        bottom = min(light.shape[0], top + strip_rows)
        noise = _field(guide, variance, top, bottom)
        tau = np.maximum(np.float32(threshold) * noise, 1e-6)
        delta = blurred[top:bottom] - chroma[top:bottom]
        change = delta * np.exp(-(delta / tau) ** 2)
        change[noise == 0] = 0
        output[top:bottom] += change
        total += float(np.abs(change).sum(dtype=np.float64))
        max_change = max(max_change, float(np.abs(change).max()))
    return output, {**audit, "disabled": False, "noise_sigma_grid": np.sqrt(variance).tolist(),
                    "sample_counts": counts.tolist(), "mean_absolute_change": total / chroma.size,
                    "max_absolute_change": max_change}
