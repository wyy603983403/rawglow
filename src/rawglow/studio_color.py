"""studio_color.py — Tier 0b / Tier 2: skin-protected color grading.

The final "studio look" grade. Pure classical CV, <200ms at 4K. Every
step that could distort skin tone (WB, clarity) accepts a skin mask and
*excludes / dials back on skin* so the grade cleans the background and
lighting without painting the face.

Pipeline order (order matters):
  1. gray_world_wb (skin excluded)   — kill color cast using the scene,
                                        not the model's skin
  2. auto_levels (luma percentile)   — recover shadow/highlight headroom
  3. clarity (skin attenuated)        — mid-frequency punch; pores untouched
  4. vibrance (sat-protected)         — final color pop, never on already-
                                        saturated or skin pixels

Float APIs use RGB float32 in [0,1]; masks HxW float [0,1].
The explicit uint16 shadow-export adapter preserves integer TIFF samples.
"""
from __future__ import annotations

import cv2
import numpy as np


def restore_source_color(source: np.ndarray, enhanced: np.ndarray,
                         strength: float = 0.0) -> np.ndarray:
    """Blend source RGB ratios into enhanced brightness, in display RGB.

    Gamut limiting can lower brightness for saturated colors. Near-black
    source pixels retain model output because their ratios are unreliable.
    This is not a white-balance correction or a denoiser.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("source color strength must be finite and in [0,1]")
    if source.shape != enhanced.shape:
        raise ValueError("source and enhanced images must have matching shapes")
    for rgb in (source, enhanced):
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32
                or not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 1)):
            raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    if strength == 0:
        return enhanced.copy()
    output = np.empty_like(enhanced)
    # Each operation is pixel-local. Strips retain the original expression
    # order without keeping several full-frame RGB temporaries alive.
    for y in range(0, source.shape[0], 64):
        src = source[y:y+64]
        target = enhanced[y:y+64]
        source_y = src[..., 0] * .299 + src[..., 1] * .587 + src[..., 2] * .114
        target_y = target[..., 0] * .299 + target[..., 1] * .587 + target[..., 2] * .114
        gain = target_y / np.maximum(source_y, 1e-6)
        gain = np.minimum(gain, 1 / np.maximum(src.max(axis=2), 1e-6))
        restored = src * gain[..., None]
        restored = np.where((source_y > 1e-6)[..., None], restored, target)
        output[y:y+64] = np.clip(target * (1 - strength) + restored * strength, 0, 1)
    return output


def lift_scene_shadows(rgb01: np.ndarray, gain: float = 1.0, *,
                       soft_gamut: bool = False) -> np.ndarray:
    """Experimental display-RGB shadow lift, not wired into the pipeline.

    The grayscale curve y*(1+(gain-1)*(1-y/.6)**2) below .6 is
    nondecreasing for gain in [1,4] and joins identity with slope one.
    Shared RGB gain preserves ratios; channel headroom limits saturation.
    This is not RAW exposure. It can reveal noise and affects all shadows,
    not just faces. A gain-4 pre-tone sample was visually rejected despite
    passing automatic QC; do not infer photographic acceptance from this API.
    Optional soft_gamut rolls the proposed maximum channel toward .999 above
    .8, preserving shared RGB ratios and already-bright source channels.
    It avoids hard channel-headroom clipping, not noise amplification.
    """
    rgb = np.asarray(rgb01)
    if not isinstance(soft_gamut, (bool, np.bool_)):
        raise ValueError("soft_gamut must be boolean")
    if not np.isfinite(gain) or not 1 <= gain <= 4:
        raise ValueError("shadow gain must be finite and in [1,4]")
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32
            or not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 1)):
        raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    if gain == 1:
        return rgb.copy()
    out = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], 64):
        strip = rgb[top:top + 64]
        lum = strip[..., 0] * .299 + strip[..., 1] * .587 + strip[..., 2] * .114
        fade = np.clip(1 - lum / .6, 0, 1)
        field = 1 + (gain - 1) * fade * fade
        maximum = strip.max(axis=2)
        if soft_gamut:
            knee = np.maximum(maximum, .8)
            # Leave float32 roundoff margin below the near-clipping threshold.
            ceiling = .999 - 4 * np.finfo(np.float32).eps
            headroom = np.maximum(ceiling - knee, 0)
            excess = np.maximum(maximum * field - knee, 0)
            target = knee + excess * headroom / np.maximum(headroom + excess, 1e-6)
            field = np.where(excess > 0,
                             np.minimum(field, target / np.maximum(maximum, 1e-6)),
                             field)
            field = np.maximum(field, 1)
        else:
            field = np.minimum(field, 1 / np.maximum(maximum, 1e-6))
        out[top:top + 64] = np.clip(strip * field[..., None], 0, 1)
    return out


def lift_scene_shadows_uint16(pixels: np.ndarray, gain: float = 1.0, *,
                              soft_gamut: bool = False, tile_rows: int = 64) -> np.ndarray:
    """Quantize the existing shadow curve with row-bounded float temporaries.

    Equivalent to the experimental exporters' float32 / 65535, shadow lift,
    round-to-nearest and uint16 conversion. Source/output still occupy O(HW);
    only temporary conversions are bounded. No scene or quality decision.
    """
    rgb = np.asarray(pixels)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint16
            or not rgb.size):
        raise ValueError("expected nonempty uint16 HxWx3 RGB")
    if (isinstance(gain, (bool, np.bool_))
            or not isinstance(gain, (int, float, np.integer, np.floating))
            or not np.isfinite(gain) or not 1 <= gain <= 4):
        raise ValueError("shadow gain must be finite and in [1,4]")
    if not isinstance(soft_gamut, (bool, np.bool_)):
        raise ValueError("soft_gamut must be boolean")  # noqa: TRY004 - match float API
    if (isinstance(tile_rows, (bool, np.bool_))
            or not isinstance(tile_rows, (int, np.integer)) or tile_rows < 1):
        raise ValueError("tile_rows must be a positive integer")
    if gain == 1:
        return rgb.copy()
    out = np.empty(rgb.shape, dtype=np.uint16)
    for top in range(0, rgb.shape[0], int(tile_rows)):
        strip = rgb[top:top + tile_rows].astype(np.float32) / 65535
        lifted = lift_scene_shadows(strip, float(gain), soft_gamut=soft_gamut)
        out[top:top + tile_rows] = np.round(lifted * 65535).astype(np.uint16)
    return out


def _masked_edge_context(rgb, mask):
    """Shared sampled context for the renderer and its gain planner."""
    stride = max(1, int(np.ceil(np.sqrt(rgb.shape[0]*rgb.shape[1]/262144))))
    sample, sample_mask = rgb[::stride, ::stride], mask[::stride, ::stride]
    lum = sample[..., 0]*.299 + sample[..., 1]*.587 + sample[..., 2]*.114
    subject, background = sample_mask >= .9, sample_mask < .05
    if subject.sum() < 32 or background.sum() < 32:
        return None
    subject_luma = float(np.median(lum[subject]))
    separation = float(np.median(lum[background])) - subject_luma
    limit = min(.60, subject_luma + separation*.5)
    if separation <= .04 or limit <= subject_luma + 1e-4:
        return None
    return subject_luma, limit


def _masked_shadow_strip(strip, a, gain, curve, edge_guard):
    """Render validated samples; a is HxWx1, context comes from full frame."""
    if gain == 1 or not np.any(a):
        return strip.copy()
    if edge_guard is not None:
        _, limit = edge_guard
        luma = strip[..., 0]*.299 + strip[..., 1]*.587 + strip[..., 2]*.114
        confidence = np.clip((a-.9)/.1, 0, 1)
        a = a * confidence * confidence * (3-2*confidence)
    if curve == "shadow":
        lifted = lift_scene_shadows(strip, gain)
    else:
        lifted = strip * (gain/(1+(gain-1)*strip.max(axis=2, keepdims=True)))
        np.clip(lifted, 0, 1, out=lifted)
    if edge_guard is not None:
        delta = lifted-strip
        delta_luma = delta[..., 0]*.299 + delta[..., 1]*.587 + delta[..., 2]*.114
        budget = .5*np.maximum(limit-luma, 0)
        scale = budget/np.maximum(budget+delta_luma, 1e-8)
        lifted = strip+delta*scale[..., None]
    return strip+(lifted-strip)*a


def lift_masked_shadows(rgb01: np.ndarray, alpha: np.ndarray,
                        gain: float = 1.0, *, curve: str = "shadow",
                        edge_safe: bool = False) -> np.ndarray:
    """Experimental display-RGB shadow curve inside a caller-reviewed matte.

    No detection or model inference; zero-alpha pixels remain exact. A matte
    can include background or miss people, so this is not automatic acceptance.
    Process strips to avoid a second full-frame lifted image plus blend delta.
    Optional "rational" uses a shared RGB multiplier with a max-channel
    highlight shoulder; neither curve represents scene-linear RAW exposure.
    ``edge_safe=True`` is an opt-in diagnostic guard for a soft matte: when
    there is a measurable bright-background/dark-subject separation, the
    lift fades to zero before reaching the background luminance and excludes
    the soft matte transition band entirely. This avoids the common matte
    halo where partially covered background pixels are brightened. If the
    separation is ambiguous, the guard returns an unchanged copy rather than
    guessing. The guard is deliberately not a production default and uses
    bounded sampled luminance statistics.
    """
    rgb = np.asarray(rgb01)
    mask = np.asarray(alpha)
    if curve not in ("shadow", "rational"):
        raise ValueError("curve must be 'shadow' or 'rational'")
    if not isinstance(edge_safe, (bool, np.bool_)):
        raise ValueError("edge_safe must be a boolean")
    if not np.isfinite(gain) or not 1 <= gain <= 4:
        raise ValueError("shadow gain must be finite and in [1,4]")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32:
        raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    if mask.shape != rgb.shape[:2] or mask.dtype != np.float32:
        raise ValueError("alpha must be float32 HxW in [0,1]")
    # Validate all strips before allocating/processing output.
    for top in range(0, rgb.shape[0], 64):
        strip, a = rgb[top:top + 64], mask[top:top + 64]
        if not np.isfinite(strip).all() or np.any(strip < 0) or np.any(strip > 1):
            raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
        if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
            raise ValueError("alpha must be float32 HxW in [0,1]")
    edge_guard = None
    if edge_safe and gain != 1:
        edge_guard = _masked_edge_context(rgb, mask)
        if edge_guard is None:
            return rgb.copy()
    out = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], 64):
        strip, a = rgb[top:top + 64], mask[top:top + 64, :, None]
        out[top:top + 64] = _masked_shadow_strip(strip, a, gain, curve, edge_guard)
    return out


def lift_face_shadows(rgb01: np.ndarray, face_boxes, *, target_luma: float = .28,
                      max_gain: float = 4.0) -> np.ndarray:
    """Experimental local shadow lift; not enabled in the production pipeline.

    A common RGB gain preserves channel ratios, unlike per-channel gamma.
    Smooth elliptical support and a shared gain field avoid double correction
    for overlapping boxes. Black remains black; highlights are not recovered.
    Input is decoded/display-referred float RGB, not sensor-linear RAW.
    """
    if (not np.isfinite([target_luma, max_gain]).all()
            or not 0 < target_luma < 1 or not 1 <= max_gain <= 4):
        raise ValueError("target_luma must be in (0,1), max_gain in [1,4]")
    rgb = np.asarray(rgb01)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32
            or not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 1)):
        raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    height, width = rgb.shape[:2]
    lum = rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114
    gain_field = np.ones((height, width), dtype=np.float32)
    for box in face_boxes:
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("face boxes must be finite xywh coordinates")
        x, y, w, h = map(float, box)
        if w <= 0 or h <= 0:
            continue
        # Clip before integer conversion, including boxes outside the image.
        x1, x2 = np.clip([x + .2*w, x + .8*w], 0, width).astype(int)
        y1, y2 = np.clip([y + .2*h, y + .8*h], 0, height).astype(int)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        median = float(np.median(lum[y1:y2, x1:x2]))
        if median >= target_luma or median < 1e-5:
            continue
        gain = min(max_gain, target_luma / median)
        left, right = np.clip([x - .3*w, x + 1.3*w], 0, width).astype(int)
        top, bottom = np.clip([y - .3*h, y + 1.3*h], 0, height).astype(int)
        yy, xx = np.mgrid[top:bottom, left:right]
        radius = np.sqrt(((xx - x - .5*w) / (.8*w))**2
                         + ((yy - y - .5*h) / (.8*h))**2)
        t = np.clip((1 - radius) / .55, 0, 1)
        support = t*t*(3 - 2*t)
        local_luma = lum[top:bottom, left:right]
        # Fade shadow correction to exactly zero above 0.65 luminance.
        shadow = np.clip((.65 - local_luma) / .35, 0, 1)
        candidate = 1 + (gain - 1) * support * shadow
        region = gain_field[top:bottom, left:right]
        np.maximum(region, candidate, out=region)
    # Prevent per-channel clipping from altering the original RGB ratios.
    ceiling = 1 / np.maximum(rgb.max(axis=2), 1e-6)
    gain_field = np.minimum(gain_field, ceiling)
    return (rgb * gain_field[..., None]).astype(np.float32)


def gray_world_wb(rgb01: np.ndarray, skin_mask: np.ndarray | None = None,
                  strength: float = 1.0, *, highlight_protect: bool = False) -> np.ndarray:
    """Gray-world white balance. If skin_mask is given, skin pixels are
    excluded from the channel-mean estimate so a large warm face doesn't
    drag the whole WB warm. `strength` blends the correction (0=identity).
    Experimental highlight protection fades the clipped correction smoothly
    between source peak channels .70 and .98. This retains source highlights,
    not lost scene detail, and does not protect subsequent grading stages.
    """
    rgb = np.clip(rgb01, 0, 1).astype(np.float32, copy=False)
    if skin_mask is not None and skin_mask.mean() < 0.95:
        w = (1.0 - np.clip(skin_mask, 0, 1))
    else:
        w = np.ones(rgb.shape[:2], dtype=np.float32)
    wsum = float(w.sum()) + 1e-6
    means = (rgb * w[..., None]).sum(axis=(0, 1)) / wsum  # (3,)
    target = float(means.mean())
    gains = target / np.maximum(means, 1e-3)
    gains = np.clip(gains, 0.6, 1.8)
    # Keep the global reduction above unchanged; only pixel-local arithmetic
    # is striped, preserving summation order and independently owned output.
    probe = rgb[:0] * (1 - strength) + (rgb[:0] * gains) * strength
    out = np.empty_like(rgb, dtype=probe.dtype)
    for y in range(0, rgb.shape[0], 64):
        rows = rgb[y:y+64]
        corrected = rows * gains[None, None, :]
        corrected = np.clip(rows * (1 - strength) + corrected * strength, 0, 1)
        if highlight_protect:
            t = np.clip((rows.max(axis=2) - .70) / .28, 0, 1)
            weight = 1 - t * t * (3 - 2 * t)
            corrected = rows + (corrected - rows) * weight[..., None]
        out[y:y+64] = corrected
    return out


def auto_levels(rgb01: np.ndarray, low_pct: float = 0.2,
                high_pct: float = 99.8) -> np.ndarray:
    """Stretch luma to the [low,high] percentile (single lo/hi applied to
    all channels — per-channel stretch would re-introduce a color cast,
    which we just removed in gray_world_wb)."""
    rgb = np.clip(rgb01, 0, 1).astype(np.float32)
    lum = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114)
    lo, hi = np.percentile(lum, [low_pct, high_pct])
    if hi - lo < 1e-3:
        return rgb
    # Bound the chosen endpoints; this still clips channels outside them.
    lo = max(lo, 0.002)
    hi = min(hi, 0.998)
    # Endpoint bounds can invert/collapse an extreme-dark or extreme-bright
    # interval even when the original percentile spread was large enough.
    if hi - lo < 1e-3:
        return rgb
    out = (rgb - lo) / (hi - lo)
    return np.clip(out, 0, 1)


def compress_adaptive_highlights(
        rgb01: np.ndarray, *, threshold: float = .60, strength: float = .55,
        detect_threshold: float = .80, min_highlight_fraction: float = .05,
        min_scene_luma: float = .55) -> np.ndarray:
    """Apply an opt-in, scene-gated highlight shoulder.

    This is a display-RGB diagnostic for bright/backlit scenes, not RAW
    exposure recovery. A bounded thumbnail first checks that the scene is
    bright enough and contains enough high-luma pixels; dark scenes and small
    specular highlights therefore return an unchanged copy. Above ``threshold``
    the luma shoulder is compressed while a shared RGB ratio preserves hue and
    leaves midtone faces unchanged. Processing is striped to avoid full-frame
    luma and ratio allocations. The shoulder alone was tried on adjacent
    backlit frames; the scene gate still needs diverse-scene validation.
    This function is not wired into the production pipeline. Compression
    cannot recover clipped detail or guarantee improved local contrast.
    """
    rgb = np.asarray(rgb01)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32
            or rgb.shape[0] == 0 or rgb.shape[1] == 0):
        raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    for top in range(0, rgb.shape[0], 64):
        rows = rgb[top:top + 64]
        if not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows > 1):
            raise ValueError("expected finite float32 HxWx3 RGB in [0,1]")
    if not np.isfinite([threshold, strength, detect_threshold,
                        min_highlight_fraction, min_scene_luma]).all():
        raise ValueError("highlight parameters must be finite")
    if not 0 <= threshold < 1 or strength < 0:
        raise ValueError("threshold must be in [0,1), strength must be >= 0")
    if not threshold < detect_threshold <= 1:
        raise ValueError("detect_threshold must be in (threshold,1]")
    if not 0 <= min_highlight_fraction <= 1:
        raise ValueError("min_highlight_fraction must be in [0,1]")
    if not 0 <= min_scene_luma <= 1:
        raise ValueError("min_scene_luma must be in [0,1]")
    if strength == 0:
        return rgb.copy()

    stride = max(1, int(np.ceil(np.sqrt(
        (rgb.shape[0] * rgb.shape[1]) / 262144))))
    sample = rgb[::stride, ::stride]
    sample_luma = (sample[..., 0] * .299 + sample[..., 1] * .587
                   + sample[..., 2] * .114)
    is_high_key = (float(sample_luma.mean()) >= min_scene_luma
                   and float((sample_luma >= detect_threshold).mean())
                   >= min_highlight_fraction)
    del sample, sample_luma
    if not is_high_key:
        return rgb.copy()

    out = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], 64):
        rows = rgb[top:top + 64]
        luma = rows[..., 0] * .299 + rows[..., 1] * .587 + rows[..., 2] * .114
        x = np.clip((luma - threshold) / (1 - threshold), 0, 1)
        shoulder = np.where(
            luma <= threshold,
            luma,
            threshold + (1 - threshold) * (x / (1 + strength * x)),
        )
        # Preserve all pixels below the knee exactly, including near-black
        # values smaller than an epsilon denominator.
        ratio = np.ones_like(luma)
        np.divide(shoulder, luma, out=ratio, where=luma > threshold)
        out[top:top + rows.shape[0]] = np.clip(
            rows * ratio[..., None], 0, 1).astype(np.float32, copy=False)
    return out


def clarity(rgb01: np.ndarray, strength: float = 0.4,
            skin_mask: np.ndarray | None = None,
            skin_attenuate: float = 0.7) -> np.ndarray:
    """Mid-frequency local contrast (the "clarity" slider). Unsharp mask
    with a large sigma. Fade the effect near black/white and bound each
    channel's change so local contrast cannot create new clipped pixels.

    If skin_mask is given, the high-pass is attenuated on skin by
    `skin_attenuate` (0..1) — studio look keeps skin micro-tone smooth
    rather than craggily over-sharpened."""
    if strength <= 0:
        return np.clip(rgb01, 0, 1)
    rgb = np.clip(rgb01, 0, 1).astype(np.float32)
    sigma = 2.0 + strength * 6.0
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    hp = rgb - blurred
    if skin_mask is not None:
        atten = (1.0 - skin_attenuate * np.clip(skin_mask, 0, 1))[..., None]
        hp = hp * atten
    amount = 0.6 + strength * 1.2
    lum = rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114
    shadows = np.clip((lum - .03) / .17, 0, 1)
    highlights = np.clip((.97 - lum) / .17, 0, 1)
    tonal_weight = shadows * shadows * (3 - 2 * shadows)
    tonal_weight *= highlights * highlights * (3 - 2 * highlights)
    delta = hp * amount * tonal_weight[..., None]
    # Retain at least 75% of existing distance from each channel endpoint.
    delta = np.clip(delta, -.25 * rgb, .25 * (1 - rgb))
    out = rgb + delta
    return np.clip(out, 0, 1)


def vibrance(rgb01: np.ndarray, strength: float = 0.25,
             protect_threshold: float = 0.45, *, skin_mask=None) -> np.ndarray:
    """Saturation boost that ramps up only on low-sat pixels (so a warm
    sky gains punch but already-vivid skin/clipping reds are not pushed
    further into posterization). ``skin_mask`` is an opt-in adaptive-path
    guard that fades the boost on caller-measured skin-like pixels; the
    default path remains numerically unchanged."""
    if strength <= 0:
        return np.clip(rgb01, 0, 1)
    rgb = np.clip(rgb01, 0, 1).astype(np.float32, copy=False)
    mask = None
    if skin_mask is not None:
        mask = np.asarray(skin_mask)
        if mask.shape != rgb.shape[:2] or not np.isfinite(mask).all():
            raise ValueError("skin_mask must be finite and match RGB height/width")
        mask = np.clip(mask, 0, 1).astype(np.float32, copy=False)
    # Each pixel is independent; keep full-frame scalar maps and RGB
    # intermediates out of the peak live set.
    def strip(rows, top=0):
        mx = rows.max(axis=-1)
        mn = rows.min(axis=-1)
        sat = np.where(mx > 1e-6, 1.0 - mn / np.maximum(mx, 1e-6), 0.0)
        sat_factor = 1.0 + strength
        protect = np.clip(sat / protect_threshold, 0, 1)
        per = sat_factor - (sat_factor - 1.0) * protect
        if mask is not None:
            skin = mask[top:top + rows.shape[0]]
            per = 1.0 + (per - 1.0) * (1.0 - skin)
        gray = rows.mean(axis=-1, keepdims=True)
        return np.clip(gray + (rows - gray) * per[..., None], 0, 1)

    out = np.empty_like(rgb, dtype=strip(rgb[:0], 0).dtype)
    for y in range(0, rgb.shape[0], 64):
        out[y:y+64] = strip(rgb[y:y+64], y)
    return out


def skin_mask_from_rgb(rgb01: np.ndarray, *, soft: bool = False) -> np.ndarray:
    """HSV + YCbCr skin gate (same rule as portrait_retouch._skin_mask_classic).
    Used by color_grade to protect skin during WB/clarity. This is a binary
    color heuristic by default, not semantic segmentation: warm backgrounds
    can pass and shadowed skin can fail. ``soft=True`` keeps the same colour
    bands in float HSV/YCbCr and returns a feathered confidence weight for the
    adaptive grade, avoiding a hard protection seam at a skin/background edge.
    Do not use either form alone for selective recoloring.
    """
    rgb = np.asarray(rgb01)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("expected HxWx3 RGB")
    if not isinstance(soft, (bool, np.bool_)):
        raise ValueError("soft must be a boolean")
    if soft:
        # Keep the soft path row-bounded as well. OpenCV float HSV uses hue in
        # 0..360 and S/V in 0..1; float YCrCb is also normalized to 0..1.
        out = np.empty(rgb.shape[:2], dtype=np.float32)

        def smoothstep(value):
            value = np.clip(value, 0.0, 1.0)
            return value * value * (3.0 - 2.0 * value)

        def band(value, low, high, feather):
            rise = smoothstep((value - (low - feather)) / feather)
            fall = smoothstep(((high + feather) - value) / feather)
            return rise * fall

        for top in range(0, rgb.shape[0], 64):
            rows = np.clip(rgb[top:top + 64], 0, 1).astype(
                np.float32, copy=False)
            hsv = cv2.cvtColor(rows, cv2.COLOR_RGB2HSV)
            ycc = cv2.cvtColor(rows, cv2.COLOR_RGB2YCrCb)
            hue = np.minimum(hsv[..., 0], 360.0 - hsv[..., 0])
            hue_weight = smoothstep((58.0 - hue) / 10.0)
            sat_weight = band(hsv[..., 1], 25 / 255.0,
                              175 / 255.0, 12 / 255.0)
            value_weight = smoothstep((hsv[..., 2] - 28 / 255.0)
                                      / (24 / 255.0))
            cr_weight = band(ycc[..., 1], 130 / 255.0,
                             185 / 255.0, 10 / 255.0)
            cb_weight = band(ycc[..., 2], 77 / 255.0,
                             127 / 255.0, 10 / 255.0)
            out[top:top + rows.shape[0]] = np.clip(
                hue_weight * sat_weight * value_weight
                * cr_weight * cb_weight, 0, 1).astype(np.float32)
        return out
    # HSV/YCbCr are pixel-local. Keep the exact legacy quantisation and
    # OpenCV formulas, but bound their temporary buffers to 64-row strips so
    # native-resolution adaptive grading does not allocate a full u8 frame.
    out = np.empty(rgb.shape[:2], dtype=np.float32)
    for top in range(0, rgb.shape[0], 64):
        rows = rgb[top:top + 64]
        u8 = (np.clip(rows, 0, 1) * 255).astype(np.uint8)
        h, s, v = cv2.split(cv2.cvtColor(u8, cv2.COLOR_RGB2HSV))
        hsv = (h <= 25) & (s >= 25) & (s <= 175) & (v >= 40)
        cr, cb = cv2.split(cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb))[1:]
        ycc = (cb >= 77) & (cb <= 127) & (cr >= 130) & (cr <= 185)
        out[top:top + rows.shape[0]] = (hsv & ycc)
    return out


def color_grade(rgb01: np.ndarray, skin_mask: np.ndarray | None = None, *,
                wb_strength: float = 0.6, do_levels: bool = True,
                clarity_strength: float = 0.35, vibrance_strength: float = 0.18,
                verbose: bool = False, wb_highlight_protect: bool = False,
                protect_skin_vibrance: bool = False) -> np.ndarray:
    """Master studio grade. WB (skin-protected) → levels → clarity
    (skin-attenuated) → vibrance. Pass 0 to skip any stage. The optional
    ``protect_skin_vibrance`` is reserved for the adaptive route; it leaves
    the historical default grade unchanged."""
    if not isinstance(protect_skin_vibrance, (bool, np.bool_)):
        raise ValueError("protect_skin_vibrance must be a boolean")
    out = np.clip(rgb01, 0, 1).astype(np.float32, copy=False)
    ops = []
    if wb_strength > 0:
        out = gray_world_wb(out, skin_mask=skin_mask, strength=wb_strength,
                            highlight_protect=wb_highlight_protect)
        ops.append(f"wb{wb_strength:.1f}")
    if do_levels:
        out = auto_levels(out)
        ops.append("levels")
    if clarity_strength > 0:
        out = clarity(out, strength=clarity_strength, skin_mask=skin_mask)
        ops.append(f"clarity{clarity_strength:.2f}")
    if vibrance_strength > 0:
        out = vibrance(
            out, strength=vibrance_strength,
            skin_mask=skin_mask if protect_skin_vibrance else None)
        ops.append(f"vibrance{vibrance_strength:.2f}")
    if verbose:
        print(f"  color_grade: {' '.join(ops)}")
    return np.clip(out, 0, 1)
