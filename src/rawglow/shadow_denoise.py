"""Opt-in, native-pixel shadow noise reduction, not skin retouching or approval.

Small-radius local statistics retain a fraction of every residual. No resizing,
8-bit conversion, face reconstruction, hue target or exposure change is used.
Noise estimated from a single rendering is uncertain: repeated fine texture can
look like noise, so defaults are conservative and photographic review is required.
"""
from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

SHADOW_DENOISE_V1 = {
    "version": 1,
    "luminance_strength": 0.45,
    "chroma_strength": 0.60,
    "luminance_sigma_px": 0.85,
    "chroma_sigma_px": 1.2,
    "shadow_full": 0.06,
    "shadow_end": 0.28,
}
POLICY = "source-shadow-local-variance-v1"
_BINS = np.array([0., .015, .04, .10, .22, 1.01], np.float32)
_CENTRES = (_BINS[:-1] + _BINS[1:]) / 2


def validate_shadow_denoise(params):
    """None preserves the existing look exactly; enabled recipes are explicit."""
    if params is None:
        return None
    if not isinstance(params, dict) or set(params) != set(SHADOW_DENOISE_V1):
        raise ValueError("complete shadow denoise parameters required")
    if type(params["version"]) is not int or params["version"] != 1:
        raise ValueError("shadow denoise version must be 1")
    clean = {"version": 1}
    for key in SHADOW_DENOISE_V1.keys() - {"version"}:
        value = params[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"{key} must be finite")
        clean[key] = float(value)
    if not all(0 <= clean[k] <= .8 for k in ("luminance_strength", "chroma_strength")):
        raise ValueError("denoise strengths must be in [0, 0.8]")
    if not all(.5 <= clean[k] <= 2 for k in ("luminance_sigma_px", "chroma_sigma_px")):
        raise ValueError("denoise radii must be in [0.5, 2] native pixels")
    if not 0 <= clean["shadow_full"] < clean["shadow_end"] <= .5:
        raise ValueError("shadow thresholds require 0 <= full < end <= 0.5")
    return clean


def _estimate(plane, source_y):
    # At most ~250k disjoint 2x2 samples, always at native spacing (no resized noise).
    stride = 2 * max(1, math.ceil(math.sqrt(plane.size / 1_000_000)))
    h, w = plane.shape
    a = plane[:h - 1:stride, :w - 1:stride]
    b = plane[1:h:stride, :w - 1:stride]
    c = plane[:h - 1:stride, 1:w:stride]
    d = plane[1:h:stride, 1:w:stride]
    diagonal = (a - b - c + d) * .5  # unit-energy Haar coefficient
    gradient = np.abs(a + b - c - d) + np.abs(a - b + c - d)
    y = source_y[:h - 1:stride, :w - 1:stride]
    values, counts = [], []
    for low, high in pairwise(_BINS):
        selected = (y >= low) & (y < high)
        if selected.sum() >= 256:
            # Lower-gradient half reduces contamination by edges; for iid noise
            # these horizontal/vertical coefficients are independent of diagonal.
            selected &= gradient <= np.median(gradient[selected])
        count = int(selected.sum())
        samples = diagonal[selected]
        sigma = (1.4826 * float(np.median(np.abs(samples - np.median(samples))))
                 if count >= 128 else 0.)
        values.append(sigma if sigma >= 1e-6 else 0.)
        counts.append(count)
    return np.array(values, np.float32), counts


def denoise_shadows(lightness, chroma, source_y, params, *, tile_rows=256):
    """Return new OKLab L, a/b and audit; inputs are never modified.

    Source linear luminance controls a smooth shadow gate, not a person boundary.
    Noise is estimated separately by source brightness in the *rendered* planes,
    not transferred from sensor coefficients. Shared a/b weights prevent separate
    channel thresholds rotating colour edges. Strong local L structure protects
    chroma as well. This does not prove that all pores/fibres are retained.
    """
    import cv2

    params = validate_shadow_denoise(params)
    if params is None:
        raise ValueError("enabled shadow denoise parameters required")
    lightness, chroma, source_y = map(np.asarray, (lightness, chroma, source_y))
    if (lightness.ndim != 2 or min(lightness.shape) < 2
            or chroma.shape != (*lightness.shape, 2) or source_y.shape != lightness.shape
            or any(x.dtype != np.float32 or not np.isfinite(x).all()
                   for x in (lightness, chroma, source_y))
            or source_y.min() < 0 or source_y.max() > 1):
        raise ValueError("finite matching float32 L/ab and source luminance in [0,1] required")
    if type(tile_rows) is not int or tile_rows < 1:
        raise ValueError("positive integer tile_rows required")
    estimates = [_estimate(p, source_y) for p in (lightness, chroma[..., 0], chroma[..., 1])]
    output_l, output_ab = lightness.copy(), chroma.copy()
    totals = np.zeros(3, np.float64)
    sigmas = (params["luminance_sigma_px"], params["chroma_sigma_px"])
    radii = [math.ceil(4 * s) for s in sigmas]
    halo = max(3, *radii)
    height = lightness.shape[0]

    def variance(p):
        mean = cv2.boxFilter(p, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        return np.maximum(cv2.boxFilter(p * p, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
                          - mean * mean, 0)

    for top in range(0, height, tile_rows):
        bottom = min(height, top + tile_rows)
        lo, hi = max(0, top - halo), min(height, bottom + halo)
        inner = slice(top - lo, bottom - lo)
        y = source_y[lo:hi]
        t = np.clip((y - params["shadow_full"])
                    / (params["shadow_end"] - params["shadow_full"]), 0, 1)
        gate = 1 - t * t * (3 - 2 * t)
        # Do not select stronger noise correction from the very same pixel's
        # negative fluctuation: this otherwise biases a noisy skin patch brighter.
        region_y = cv2.boxFilter(y, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
        noise = [np.interp(region_y, _CENTRES, s).astype(np.float32) for s, _ in estimates]
        l = lightness[lo:hi]
        var_l = variance(l)
        l_weight = np.minimum(1, noise[0] ** 2 / np.maximum(var_l, 1e-12))
        ab = chroma[lo:hi]
        # A chromatic edge in either component protects both, including equal-L edges.
        ab_weight = np.ones_like(l)
        for channel in range(2):
            np.minimum(ab_weight, noise[channel + 1] ** 2
                       / np.maximum(variance(ab[..., channel]), 1e-12), out=ab_weight)
        structure = np.clip((var_l / np.maximum(noise[0] ** 2, 1e-12) - 2) / 6, 0, 1)
        ab_weight *= 1 - .8 * structure
        radius = radii[1]
        ab_delta = cv2.GaussianBlur(ab, (2 * radius + 1, 2 * radius + 1), sigmas[1],
                                    borderType=cv2.BORDER_REFLECT) - ab
        bound = np.maximum(1, np.maximum(
            np.abs(ab_delta[..., 0]) / np.maximum(2 * noise[1], 1e-12),
            np.abs(ab_delta[..., 1]) / np.maximum(2 * noise[2], 1e-12)))
        ab_delta /= bound[..., None]  # one vector bound, not separate a/b clipping
        for channel, p in enumerate((l, ab[..., 0], ab[..., 1])):
            weight = l_weight if channel == 0 else ab_weight
            strength = params["luminance_strength" if channel == 0 else "chroma_strength"]
            # Bound the correction at edges/outliers as well as retaining residuals.
            if channel == 0:
                radius = radii[0]
                smooth = cv2.GaussianBlur(p, (2 * radius + 1, 2 * radius + 1), sigmas[0],
                                          borderType=cv2.BORDER_REFLECT)
                delta = np.clip(smooth - p, -2 * noise[0], 2 * noise[0])
            else:
                delta = ab_delta[..., channel - 1]
            change = (strength * gate * weight * delta)[inner]
            target = output_l[top:bottom] if channel == 0 else output_ab[top:bottom, :, channel - 1]
            target += change
            totals[channel] += np.abs(change).sum(dtype=np.float64)
    return output_l, output_ab, {
        "policy": POLICY, "params": params,
        "noise_sigma_Lab_by_source_band": [s.tolist() for s, _ in estimates],
        "estimator_samples_Lab_by_source_band": [counts for _, counts in estimates],
        "source_band_edges": _BINS.tolist(),
        "mean_absolute_change_Lab": (totals / lightness.size).tolist(),
        "quality_approved": False,
    }
