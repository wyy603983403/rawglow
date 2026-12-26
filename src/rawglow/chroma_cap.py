"""Camera-referenced chroma reduction with a checked 16-bit encoding."""

import numpy as np

from .clothing_colour import in_gamut_linear, oklab
from .look import srgb_encode


def colour_cap(source, camera, cap, weight):
    lab = oklab(source, 65535)
    cam = oklab(camera, 255)
    c0 = np.hypot(cam[:, 1], cam[:, 2])
    c1 = np.hypot(lab[:, 1], lab[:, 2])
    target = c0 * cap
    selected = (c1 > target) & (weight > 0)
    fixed = lab[selected]
    ratio = np.maximum(0, target[selected] - 0.00002) / c1[selected]
    fixed[:, 1:] *= (1 - weight[selected] * (1 - ratio))[:, None]

    def encode(values):
        return np.rint(srgb_encode(in_gamut_linear(values)) * 65535).astype(np.uint16)

    # Exactly the target at full weight, so callers can check c2 against c0 * cap.
    bound = target[selected] + (1 - weight[selected]) * (c1[selected] - target[selected])
    rendered = encode(fixed)
    result = oklab(rendered, 65535)
    above = np.hypot(result[:, 1], result[:, 2]) > bound + 1e-6
    repairs = int(above.sum())
    if repairs:
        # A single dark RGB16 code step can be larger than the nominal OKLab
        # rounding margin. Find the closest lower representable chroma.
        trial = fixed[above].copy()
        vector = trial[:, 1:].copy()
        limit = bound[above] + 1e-6
        trial[:, 1:] = 0
        best = encode(trial)
        neutral = np.rint(best.mean(axis=1)).astype(np.uint16)
        best[:] = neutral[:, None]
        lo = np.zeros(len(trial), np.float32)
        hi = np.ones(len(trial), np.float32)
        for _ in range(10):
            midpoint = (lo + hi) * 0.5
            trial[:, 1:] = vector * midpoint[:, None]
            candidate = encode(trial)
            converted = oklab(candidate, 65535)
            accepted = np.hypot(converted[:, 1], converted[:, 2]) <= limit
            best[accepted] = candidate[accepted]
            lo = np.where(accepted, midpoint, lo)
            hi = np.where(accepted, hi, midpoint)
        rendered[above] = best
        result[above] = oklab(best, 65535)
    out = source.copy()
    out[selected] = rendered
    c2 = c1.copy()
    c2[selected] = np.hypot(result[:, 1], result[:, 2])
    if len(result):
        delta_light = float(np.max(np.abs(result[:, 0] - lab[selected, 0])))
        origin = lab[selected, 1:]
        changed = result[:, 1:]
        angle = np.degrees(
            np.arctan2(
                origin[:, 0] * changed[:, 1] - origin[:, 1] * changed[:, 0],
                (origin * changed).sum(axis=1),
            )
        )
        angles = np.abs(angle[c2[selected] > 0.005])
        delta_hue = float(angles.max()) if angles.size else 0.0
    else:
        delta_light = delta_hue = 0.0
    return out, c0, c1, c2, delta_light, delta_hue, repairs
