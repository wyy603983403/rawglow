"""Explicit black-anchored plateau shadow curve; not photographic acceptance."""
from numbers import Real

import numpy as np


def validate_contrast_curve(settings):
    keys = {'toe_end', 'shoulder_start', 'highlight', 'min_slope'}
    if not isinstance(settings, dict) or set(settings) not in (keys, keys | {'rgb_mode'}):
        raise ValueError('complete explicit contrast curve settings required')
    mode = settings.get('rgb_mode', 'ratio')
    if not isinstance(mode, str) or mode not in ('ratio', 'achromatic_offset'):
        raise ValueError('rgb_mode must be ratio or achromatic_offset')
    normalized = {}
    for key in keys:
        value = settings[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError('finite numeric contrast curve settings required')  # noqa: TRY004 - policy API
        try:
            converted = float(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError('finite numeric contrast curve settings required') from error
        if not np.isfinite(converted):
            raise ValueError('finite numeric contrast curve settings required')
        normalized[key] = converted
    a, b, c, m = (normalized[key] for key in
                  ('toe_end', 'shoulder_start', 'highlight', 'min_slope'))
    if not 0 < a <= b < c <= .6 or not 0 < m < 1:
        raise ValueError('require 0<toe_end<=shoulder_start<highlight<=.6 and 0<min_slope<1')
    result = {key:normalized[key] for key in sorted(keys)}
    if 'rgb_mode' in settings:
        result['rgb_mode'] = mode
    return result


def lift_contrast_shadows_uint16(pixels, gain, *, curve_settings, tile_rows=64):
    """Native shared-RGB additive plateau, without spatial masks or filtering.

    y is the SAME encoded Rec.709 proxy as exposure QC, not physical luminance.
    delta = strength*(1-m)*(c-b)/1.5, strength=(gain-1)/3. Smoothstep rises
    on [0,a], stays one on [a,b], falls on [b,c]. The unquantized grayscale
    F=y+delta*window is monotone with F'>=m and F'=1 on the plateau. Shoulder
    compression is unavoidable when brighter shadows must rejoin identity.
    The bound does NOT promise coloured-image gradients, local contrast under
    gamut limiting, perceptual saturation, skin colour or aesthetic acceptance.

    Gain denotes normalized curve strength, NOT RAW EV or RGB multiplication.
    Source y>=c is copied exactly. RGB ratios share one scalar; maximum-channel
    headroom caps it below .999, never darkening already-bright source channels.
    Quantization perturbs ratios/slopes. No source black-level inference, blur,
    resize, sharpening, white balance or automatic editing approval is involved.
    Explicit achromatic_offset instead adds equal encoded-channel offsets,
    preserving channel differences within rounding, not perceptual saturation.
    """
    settings = validate_contrast_curve(curve_settings)
    rgb = np.asarray(pixels)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint16 or not rgb.size:
        raise ValueError('nonempty native uint16 RGB required')
    if (isinstance(gain, (bool, np.bool_)) or not isinstance(gain, Real)
            or not 1 <= gain <= 4):
        raise ValueError('finite contrast curve gain in [1,4] required')
    if type(tile_rows) is not int or tile_rows < 1:
        raise ValueError('positive integer tile_rows required')
    if gain == 1:
        return rgb.copy()
    a, b, c, m = (settings[key] for key in
                  ('toe_end', 'shoulder_start', 'highlight', 'min_slope'))
    delta = (float(gain)-1)/3 * (1-m)*(c-b)/1.5
    weights = np.array([.2126, .7152, .0722], np.float64)
    ceiling = .999-4*np.finfo(np.float32).eps
    out = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], tile_rows):
        source = rgb[top:top+tile_rows]
        strip = source.astype(np.float64)/65535
        y = strip @ weights
        # Bound before division, including subnormal but positive settings.
        rise = np.minimum(y, a)/a
        fall = np.clip(y-b, 0, c-b)/(c-b)
        window = rise*rise*(3-2*rise)*(1-fall*fall*(3-2*fall))
        maximum = strip.max(axis=2)
        if settings.get('rgb_mode', 'ratio') == 'achromatic_offset':
            shift = np.minimum(delta*window, np.maximum(0, ceiling-maximum))
            rendered = np.rint((strip+shift[..., None])*65535).astype(np.uint16)
        else:
            field = 1+delta*window/np.maximum(y, np.finfo(np.float64).tiny)
            allowed = np.maximum(1, ceiling/np.maximum(maximum, np.finfo(np.float64).tiny))
            field = np.minimum(field, allowed)
            rendered = np.rint(np.minimum(strip*field[..., None], 1)*65535).astype(np.uint16)
        preserved = (y >= c) | (maximum == 0)
        rendered[preserved] = source[preserved]
        out[top:top+tile_rows] = rendered
    return out


def lift_contrast_shadows_float(rgb01, gain, *, curve_settings, tile_rows=64):
    """Same pixel-local plateau in FP32, with no intermediate u16/u8 encode.

    Exact identity at/above the explicit highlight boundary and black; no
    spatial mask, blur or warp. This changes brightness, not white balance.
    Float32 rounding and gamut headroom still limit RGB ratios/gradients;
    the analytic neutral-axis slope is not a photographic/detail guarantee.
    Explicit achromatic_offset adds one equal encoded-channel offset limited
    by max-channel headroom. It preserves encoded channel differences (up to
    FP32 rounding), not physical chromaticity, perceptual saturation, WB or
    natural skin. Ratio mode and all legacy defaults are unchanged.
    """
    settings = validate_contrast_curve(curve_settings)
    rgb = np.asarray(rgb01)
    if rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError('nonempty normalized float32 RGB required')
    if (isinstance(gain, (bool, np.bool_)) or not isinstance(gain, Real)
            or not np.isfinite(gain) or not 1 <= gain <= 4):
        raise ValueError('finite contrast curve gain in [1,4] required')
    if type(tile_rows) is not int or tile_rows < 1:
        raise ValueError('positive integer tile_rows required')
    for top in range(0, rgb.shape[0], tile_rows):
        strip = rgb[top:top+tile_rows]
        if not np.isfinite(strip).all() or strip.min() < 0 or strip.max() > 1:
            raise ValueError('finite float32 RGB in [0,1] required')
    if gain == 1:
        return rgb.copy()
    a, b, c, m = (settings[key] for key in
                  ('toe_end', 'shoulder_start', 'highlight', 'min_slope'))
    delta = (float(gain)-1)/3 * (1-m)*(c-b)/1.5
    weights = np.array([.2126, .7152, .0722], np.float64)
    ceiling = .999-4*np.finfo(np.float32).eps
    out = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], tile_rows):
        source = rgb[top:top+tile_rows]
        strip = source.astype(np.float64)
        y = strip @ weights
        rise = np.minimum(y, a)/a
        fall = np.clip(y-b, 0, c-b)/(c-b)
        window = rise*rise*(3-2*rise)*(1-fall*fall*(3-2*fall))
        maximum = strip.max(axis=2)
        if settings.get('rgb_mode', 'ratio') == 'achromatic_offset':
            shift = np.minimum(delta*window, np.maximum(0, ceiling-maximum))
            rendered = (strip+shift[..., None]).astype(np.float32)
        else:
            field = 1+delta*window/np.maximum(y, np.finfo(np.float64).tiny)
            allowed = np.maximum(1, ceiling/np.maximum(maximum, np.finfo(np.float64).tiny))
            field = np.minimum(field, allowed)
            rendered = np.minimum(strip*field[..., None], 1).astype(np.float32)
        preserved = (y >= c) | (maximum == 0)
        rendered[preserved] = source[preserved]
        out[top:top+tile_rows] = rendered
    return out
