"""Finishing "look" on the developed sRGB master: exposure, contrast, colour, sky.

This is the colour stage the native baseline deliberately leaves out. It runs on
the full-resolution 16-bit sRGB rendering Darktable produced and returns a new
16-bit sRGB image; nothing is resized, and the developed file is not modified.
All steps are deterministic numpy/OpenCV float32 arithmetic in row strips, so
peak memory is a few full-size single-channel planes, not several RGB copies.

Steps (all strengths are explicit parameters, recorded in the job recipe):

1. Exposure: a per-image target median luminance (normally from the camera's
   embedded JPEG, i.e. what the camera itself rendered) gives a gain in
   ``[1, max_gain]``. The gain is applied through a blurred-luminance mask so it
   lifts shadows and midtones while bright regions (sky, white walls) keep gain
   1; a separate shadow lift of up to ``shadow_lift_ev`` raises dark regions
   (backlit subjects) independent of the reference. Both masks use the larger of
   blurred and own luminance, so bright pixels beside dark regions are not
   lifted. With people protection the fade between the two is slowed for large
   gains (``LIFT_POLICY``), so midtones keep at least half of their contrast.
   The fill light on dark faces is slowed in the same way (``FILL_POLICY``).
   A soft shoulder above ``shoulder`` compresses rather than clips.
2. Contrast: a midtone S-curve on OKLab lightness that fades out in the
   highlights, plus a small-radius-clipped local contrast ("clarity").
3. Colour: vibrance on OKLab chroma that skips near-neutral pixels (no tint on
   grey walls or white clouds), eases off already saturated colours and gives
   skin no boost: skin-coloured pixels (a full-weight hue core with feathered
   edges, at skin-like chroma only) keep the saturation the exposure gave them, so
   a strongly lifted face does not turn red. Vivid orange/red objects are above
   the skin chroma ceiling and keep their boost.
   Before any of this, colour noise is reduced: OKLab a/b are smoothed, but only
   differences at the image's own measured noise level are accepted, so the boosts
   below do not amplify noise and real colour detail is kept.
4. Sky: bright, blue-hued, already-chromatic pixels get extra chroma and a little
   less lightness; white clouds and grey haze are excluded by the chroma ramp, so
   no blue is invented where the sensor recorded none.
5. Gamut: out-of-sRGB results shrink chroma at constant OKLab lightness.

There is no quality approval here; the recipe records ``quality_approved=false``.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np

LOOK_V1 = {
    "version": 1,
    "max_gain": 2.0,
    "lift_sigma": 0.004,
    "lift_protect": [0.18, 0.55],
    "shadow_lift_ev": 0.7,
    "shadow_range": [0.015, 0.12],
    "shadow_sigma": 0.01,
    "face_target": 0.22,
    "face_max_ev": 1.0,
    "face_protect": [0.28, 0.5],
    "face_ellipse": [2.0, 3.5],
    "face_centre": 1.6,
    "face_feather": [0.25, 1.0],
    "matte_feather": 0.003,
    "chroma_denoise_sigma": 0.002,
    "chroma_denoise_threshold": 3.0,
    "shoulder": 0.8,
    "contrast": 0.18,
    "contrast_pivot": 0.55,
    "contrast_highlight_fade": [0.75, 0.95],
    "clarity": 0.25,
    "clarity_sigma": 0.004,
    "clarity_skin_keep": 0.6,
    "clarity_clip": 0.08,
    "vibrance": 0.55,
    "neutral_chroma": [0.012, 0.042],
    "saturated_chroma": [0.10, 0.25],
    "skin_hue": 50.0,
    "skin_core": 20.0,
    "skin_width": 45.0,
    "skin_chroma_max": [0.12, 0.18],
    "skin_keep": 1.0,
    "sky": 0.65,
    "sky_hue": 250.0,
    "sky_width": 45.0,
    "sky_chroma": [0.012, 0.037],
    "sky_lightness": [0.45, 0.65],
    "sky_boost": 1.3,
    "sky_darken": 0.15,
    "cloud_clarity": 0.35,
    "cloud_sigma": 0.02,
    "cloud_lightness": [0.6, 0.8],
}
LOOK_PRESETS = {
    "natural": {**LOOK_V1, "contrast": 0.10, "clarity": 0.15, "vibrance": 0.25, "sky": 0.35},
    "vivid": dict(LOOK_V1),
    "rich": {**LOOK_V1, "contrast": 0.26, "clarity": 0.32, "vibrance": 0.85, "sky": 1.0},
}
STRIP = 256

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def validate_look(params: dict) -> dict:
    """Exactly the LOOK_V1 keys, finite numbers in sane ranges; returns a JSON-safe copy."""
    if not isinstance(params, dict) or set(params) != set(LOOK_V1):
        raise ValueError("complete look parameters required")
    clean = {}
    for key, default in LOOK_V1.items():
        value = params[key]
        if isinstance(default, list):
            if (not isinstance(value, list) or len(value) != 2
                    or not all(_finite(v) for v in value) or not value[0] < value[1]):
                raise ValueError(f"{key} must be an increasing finite pair")
            clean[key] = [float(v) for v in value]
        elif key == "version":
            if value != 1 or isinstance(value, bool):
                raise ValueError("only look version 1 exists")
            clean[key] = 1
        else:
            if not _finite(value):
                raise ValueError(f"{key} must be finite")
            clean[key] = float(value)
    if not 1 <= clean["max_gain"] <= 4 or not 0 < clean["shoulder"] < 1:
        raise ValueError("max_gain in [1,4] and shoulder in (0,1) required")
    for key in ("contrast", "clarity", "vibrance", "sky", "sky_darken", "skin_keep",
                "clarity_skin_keep", "shadow_lift_ev", "cloud_clarity", "face_max_ev"):
        if not 0 <= clean[key] <= 1.5:
            raise ValueError(f"{key} must be within [0, 1.5]")
    if not all(0 < clean[k] <= 0.05 for k in ("lift_sigma", "clarity_sigma", "shadow_sigma",
                                               "cloud_sigma", "matte_feather",
                                               "chroma_denoise_sigma")):
        raise ValueError("blur sigmas are fractions of the long side in (0, 0.05]")
    if (not 0 <= clean["chroma_denoise_threshold"] <= 10
            or not 0.05 <= clean["face_target"] <= 0.6 or not 0 <= clean["sky_boost"] <= 3
            or not 0 <= clean["face_centre"] <= 4):
        raise ValueError("face_target in [0.05, 0.6], sky_boost in [0, 3], face_centre in [0, 4]")
    if not 0 <= clean["skin_core"] < clean["skin_width"] <= 90:
        raise ValueError("0 <= skin_core < skin_width <= 90 degrees required")
    return clean


def _finite(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb_encode(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055).astype(np.float32)


def _to_lab(linear):
    lms = np.cbrt(np.maximum(linear, 0).astype(np.float64) @ _M1.T)
    return (lms @ _M2.T).astype(np.float32)


def _to_linear(lab):
    return (((lab.astype(np.float64) @ _M2I.T) ** 3) @ _M1I.T).astype(np.float32)


def _smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def _hue_weight(hue, centre, width, core=0.0):
    """1 within ``core`` degrees of ``centre``, falling linearly to 0 at ``width``."""
    distance = np.abs(((hue - centre + 180) % 360) - 180)
    return np.clip((width - distance) / (width - core), 0, 1)


def reference_median_luminance(rgb8) -> float:
    """Median linear luminance of an encoded sRGB 8-bit image (the camera's JPEG)."""
    rgb8 = np.asarray(rgb8)
    if rgb8.ndim != 3 or rgb8.shape[2] != 3 or rgb8.dtype != np.uint8 or rgb8.size < 3 * 64:
        raise ValueError("8-bit RGB reference image required")
    return float(np.median(srgb_decode(rgb8.astype(np.float32) / 255) @ LUMA))


def _gauss(plane, sigma_px):
    import cv2
    return cv2.GaussianBlur(plane, (0, 0), sigmaX=float(sigma_px), sigmaY=float(sigma_px),
                            borderType=cv2.BORDER_REFLECT)


def _box(plane, radius):
    import cv2
    size = 2 * radius + 1
    return cv2.boxFilter(plane, -1, (size, size), normalize=True, borderType=cv2.BORDER_REFLECT)


def _denoise_chroma(chroma_ab, lightness, params, long_side, *, gaussian=None) -> float:
    """In place: noise-thresholded smoothing of OKLab a/b; lightness is never touched.

    The chroma noise level is estimated from the image itself (robust MAD of a 3x3
    high-pass). Each channel is Gaussian-smoothed, and a pixel accepts the smoothed
    value only to the extent the difference looks like noise: weight
    exp(-(d / (threshold * sigma_noise))^2). Differences far above the noise level
    (edges, foliage, skin texture, colour boundaries) are left alone, so there are no
    halos and no hard patch boundaries. A noise-free image is left unchanged.
    Runs before any chroma boost. Returns the mean absolute change (audit).
    """
    gaussian = _gauss if gaussian is None else gaussian
    sigma_px = params["chroma_denoise_sigma"] * long_side
    if sigma_px < 0.5 or params["chroma_denoise_threshold"] == 0:
        return 0.0
    total = 0.0
    for channel in range(2):
        p = np.ascontiguousarray(chroma_ab[..., channel])
        high = (p - _box(p, 1))[::2, ::2]
        noise = 1.4826 * float(np.median(np.abs(high - np.median(high)))) / 0.943
        tau = np.float32(max(params["chroma_denoise_threshold"] * noise, 1e-6))
        d = gaussian(p, sigma_px) - p
        change = d * np.exp(-(d / tau) ** 2)
        total += float(np.abs(change).mean())
        chroma_ab[..., channel] = p + change
    return total / 2


def validate_regional_chroma(params):
    """Validate the complete frozen v2 experiment; None keeps legacy smoothing.

    Constants used internally by the regional estimator are checked as well as
    its explicit call arguments. A recipe cannot claim a sampling policy that
    the loaded implementation does not actually use.
    """
    if params is None:
        return None
    from . import regional_chroma as regional

    expected = {"policy": "regional-multiscale-chroma-research-v2", "cell": 512,
                "minimum_samples": 128, "sample_step": 4,
                "native_highpass_sizes": [3, 5, 9],
                "native_repeat_lags": list(range(4, 17)),
                "lightness_centres": [.0625, .1875, .3125, .4375,
                                      .5625, .6875, .8125, .9375],
                "strip_rows": 256}
    integers = ("cell", "minimum_samples", "sample_step", "strip_rows")
    if (not isinstance(params, dict) or params != expected
            or any(type(params[key]) is not int for key in integers)
            or any(not isinstance(params[key], list) for key in
                   ("native_highpass_sizes", "native_repeat_lags", "lightness_centres"))
            or any(type(value) is not int for key in
                   ("native_highpass_sizes", "native_repeat_lags") for value in params[key])):
        raise ValueError("complete frozen regional chroma v2 parameters required")
    loaded = {"policy": regional.POLICY, "cell": regional.CELL,
              "minimum_samples": regional.MIN_SAMPLES, "sample_step": regional.SAMPLE_STEP,
              "native_highpass_sizes": list(regional.SCALES),
              "native_repeat_lags": list(regional.LAGS),
              "lightness_centres": regional.CENTRES.tolist(), "strip_rows": 256}
    if loaded != expected:
        raise ValueError("loaded regional chroma implementation differs from frozen v2")
    return {key: value.copy() if isinstance(value, list) else value
            for key, value in params.items()}


# A detected "face" whose core is clearly coloured outside skin hues (a yellow
# cartoon statue, a printed mascot) is not lifted. Grey or very dark cores keep
# the lift: a backlit face can lose most of its chroma. Hues are signed degrees:
# real faces under red stage light or smeared with red food reach -20 deg, while
# the yellow statues that motivated the rule sit at 92-96 deg.
FACE_SKIN_HUE = (-30.0, 80.0)
FACE_SKIN_MIN_CHROMA = 0.02
# The developed core alone also flags real faces under a coloured cast (green
# foliage light, a blue dress filling a top-down head). When the aligned camera
# JPEG is available, a face is skipped only if its camera core is non-skin too,
# with a clearly coloured chroma: the yellow statues measure 0.066-0.078 there,
# cast real faces at most 0.037.
FACE_CAMERA_POLICY = "camera-confirmed-non-skin-face-v2"
FACE_CAMERA_MIN_CHROMA = 0.05


class FaceCameraUnavailable(Exception):
    """The camera JPEG could not be read or aligned to confirm a face skip."""


def _median_hue_chroma(lab):
    lab = lab.reshape(-1, 3)
    a_med, b_med = float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))
    return math.degrees(math.atan2(b_med, a_med)) % 360, math.hypot(a_med, b_med)


def _is_skin_hue(hue_deg):
    return FACE_SKIN_HUE[0] <= (hue_deg + 180) % 360 - 180 <= FACE_SKIN_HUE[1]


def _face_lift(luminance, faces, params, core_lab=None, camera_lab=None):
    """Per-face EV plane: lift each dark face toward ``face_target`` inside a feathered ellipse.

    ``core_lab(y0, y1, x0, x1)`` returns OKLab pixels of a face core; when given,
    cores with a definite non-skin hue are recorded and not lifted.
    ``camera_lab(y0, y1, x0, x1)`` returns OKLab camera JPEG pixels of the same core.
    When given, it is called only for a core that ``core_lab`` would skip, and the
    face is skipped only if the camera core is non-skin with at least
    ``FACE_CAMERA_MIN_CHROMA``. If it raises :class:`FaceCameraUnavailable`, the
    ``core_lab`` decision stands and the reason is recorded.
    """
    height, width = luminance.shape
    plane, records = None, []
    rx_scale, ry_scale = params["face_ellipse"]
    f0, f1 = params["face_feather"]
    for face in faces:
        x, y, w, h = (float(face[k]) for k in ("x", "y", "w", "h"))
        if not all(map(math.isfinite, (x, y, w, h))) or w < 4 or h < 4:
            raise ValueError("finite face boxes of at least 4 px required")
        ix0, iy0 = int(max(0, x + 0.25 * w)), int(max(0, y + 0.25 * h))
        ix1, iy1 = int(min(width, x + 0.75 * w)), int(min(height, y + 0.75 * h))
        if ix1 - ix0 < 2 or iy1 - iy0 < 2:
            continue
        median = float(np.median(luminance[iy0:iy1, ix0:ix1]))
        ev = float(np.clip(math.log2(params["face_target"] / max(median, 1e-4)), 0,
                           params["face_max_ev"]))
        record = {"box": [round(x), round(y), round(w), round(h)],
                  "median_before": round(median, 4), "ev": round(ev, 3)}
        records.append(record)
        if ev >= 0.05 and core_lab is not None:
            hue, chroma = _median_hue_chroma(core_lab(iy0, iy1, ix0, ix1))
            skip = chroma >= FACE_SKIN_MIN_CHROMA and not _is_skin_hue(hue)
            if skip and camera_lab is not None:
                try:
                    camera_hue, camera_chroma = _median_hue_chroma(camera_lab(iy0, iy1, ix0, ix1))
                except FaceCameraUnavailable as exc:
                    record["camera_check"] = {"fallback": str(exc)}
                else:
                    skip = (camera_chroma >= FACE_CAMERA_MIN_CHROMA
                            and not _is_skin_hue(camera_hue))
                    record["camera_check"] = {"hue_deg": round(camera_hue, 1),
                                              "chroma": round(camera_chroma, 4), "skip": skip}
                    if not skip:
                        record["core_hue_deg"] = round(hue, 1)
            if skip:
                record.update(ev=0.0, skipped="non_skin_hue", core_hue_deg=round(hue, 1))
                continue
        if ev < 0.05:
            continue
        # "Fill light": a large, soft ellipse centred below the face covers head and body,
        # so the lift reads as light falling on the person rather than a lit-up face patch.
        cx, cy, rx, ry = x + w / 2, y + params["face_centre"] * h, rx_scale * w, ry_scale * h
        bx0, bx1 = int(max(0, cx - f1 * rx)), int(min(width, cx + f1 * rx + 1))
        by0, by1 = int(max(0, cy - f1 * ry)), int(min(height, cy + f1 * ry + 1))
        if bx1 <= bx0 or by1 <= by0:
            continue
        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        if plane is None:
            plane = np.zeros((height, width), np.float32)
        np.maximum(plane[by0:by1, bx0:bx1], np.float32(ev) * (1 - _smooth(f0, f1, d)),
                   out=plane[by0:by1, bx0:bx1])
    return plane, records


# Out-of-gamut colours move to the gamut edge at constant OKLab lightness and hue.
# The 0.85 steps of LOOK_V1 instead cut 0, 15, 28 ... % of the chroma, which drew
# contour lines across smooth vivid surfaces. LOOK_V1 (vivid) keeps its own pixels.
GAMUT_POLICY = "continuous-gamut-edge-v1"


def _out_of_gamut(linear):
    return (linear < -1e-4).any(-1) | (linear > 1 + 1e-4).any(-1)


def _fit_gamut(lab, to_linear):
    """(linear RGB, pixels moved) with only as much chroma removed as the gamut needs."""
    linear = to_linear(lab)
    bad = _out_of_gamut(linear)
    if bad.any():
        trial = lab[bad]
        chroma = trial[:, 1:].copy()
        lower = np.zeros((len(trial), 1), np.float32)
        upper = np.ones_like(lower)
        for _ in range(12):
            middle = (lower + upper) * np.float32(0.5)
            trial[:, 1:] = chroma * middle
            outside = _out_of_gamut(to_linear(trial))[:, None]
            lower, upper = np.where(outside, lower, middle), np.where(outside, middle, upper)
        trial[:, 1:] = chroma * lower
        linear[bad] = to_linear(trial)
    return linear, int(bad.sum())


# The exposure gain fades out between the two ``lift_protect`` luminances. The
# larger the gain, the steeper that fade: at gain 1.9 a whole stop of midtones came
# out at one brightness, which showed as flat patches on arms and dresses, and at
# 2.0 their order reversed. The slope of log output against log input is
# 1 - ln(gain) * rate, where rate is the fade's speed in log luminance, so the
# speed is capped where it would leave less than LIFT_MIN_SLOPE. The fade then ends
# later. No pixel gets darker, and gains the cap does not reach keep their pixels
# (about 1.376 for LOOK_V1). LOOK_V1 without people protection keeps its own pixels.
LIFT_POLICY = "slope-floor-exposure-lift-v1"
LIFT_MIN_SLOPE = 0.5


def _lift_fade(lo, hi, gain, min_slope):
    """None when the plain fade keeps ``min_slope``, else (x_a, s_a, cap, x_p, x_b, stretch, end).

    The plain fade is followed up to ``x_a``, where its speed reaches ``cap``. From
    there the weight grows by ``cap`` per unit of log luminance up to ``x_p``. Then
    comes the plain fade's own ending, from ``x_b`` on, stretched ``stretch`` times in
    log luminance, so the slope returns to 1 as gently as it left. ``end`` is where
    the weight reaches 1.
    """
    if gain <= 1:
        return None
    rho, cap = lo / (hi - lo), (1 - min_slope) / math.log(gain)

    def rate(t):  # d smoothstep / d log x at x = lo + t * (hi - lo)
        return 6 * t * (1 - t) * (rho + t)

    peak = ((1 - rho) + math.sqrt((1 - rho) ** 2 + 3 * rho)) / 3
    if rate(peak) <= cap:
        return None

    def crossing(below, above):  # rate(below) < cap < rate(above)
        for _ in range(64):
            middle = (below + above) / 2
            below, above = (middle, above) if rate(middle) < cap else (below, middle)
        return (below + above) / 2

    t_a, t_b = crossing(0.0, peak), crossing(1.0, peak)
    s_a, s_b = (t * t * (3 - 2 * t) for t in (t_a, t_b))
    x_a, x_b = lo + t_a * (hi - lo), lo + t_b * (hi - lo)
    # The stretched ending carries stretch * (1 - s_b) of the weight; the rest is the capped part.
    stretch = min(max(math.log(x_a / lo) / math.log(hi / x_b), 1.0), (1 - s_a) / (1 - s_b))
    x_p = x_a * math.exp((1 - s_a - stretch * (1 - s_b)) / cap)
    return x_a, s_a, cap, x_p, x_b, stretch, x_p * (hi / x_b) ** stretch


def _lift_weight(lo, hi, x, gain, min_slope=None):
    """Share of the exposure gain withheld at lifted luminance ``x``: 0 dark, 1 bright."""
    fade = None if min_slope is None else _lift_fade(lo, hi, gain, min_slope)
    if fade is None:
        return _smooth(lo, hi, x)
    x_a, s_a, cap, x_p, x_b, stretch, _ = fade
    weight = _smooth(lo, hi, np.minimum(x, np.float32(x_a)))
    capped = (x > x_a) & (x <= x_p)
    weight[capped] = s_a + cap * np.log(x[capped] / np.float32(x_a))
    ending = x > x_p
    late = x_b * np.power(x[ending] / np.float32(x_p), np.float32(1 / stretch))
    weight[ending] = 1 - stretch * (1 - _smooth(lo, hi, late))
    return weight


# The fill light on dark faces fades out between the two ``face_protect`` luminances.
# That fade is steeper still: from half a stop of fill on it reversed the order of
# light tones, which took the folds out of pale clothing beside the face. It gets the
# same floor, pixel by pixel, because the fill differs from pixel to pixel. The slowed
# fade must also end by white (luminance 1): past it, the shoulder would darken the
# highlights of the whole photo. For LOOK_V1 half of the contrast is kept up to 0.86
# stops of fill and 0.42 at one stop. Up to 0.266 stops the pixels do not change.
FILL_POLICY = "slope-floor-face-fill-v1"


@lru_cache(maxsize=4)
def _fill_fades(lo, hi, min_slope):
    """(first, last, table): fills between ``first`` and ``last`` stops need slower fades.

    ``table[i, j]`` is the share withheld at the i-th of 65 fills and the j-th of 513 even
    steps in log luminance from ``lo`` to white. The fills go from ``first`` to ``last``
    in steps that grow evenly, as the fade changes fastest just past ``first``. The fade of
    ``last`` ends at white; stronger fills use it too. None when there is no such range.
    """
    def boundary(inside, below, above):
        for _ in range(40):
            middle = (below + above) / 2
            fade = _lift_fade(lo, hi, 2 ** middle, min_slope)
            below, above = (middle, above) if inside(fade) else (below, middle)
        return below

    if not 0 < lo < hi < 1:
        return None
    first = boundary(lambda fade: fade is None, 0.0, 2.0)
    last = boundary(lambda fade: fade is None or fade[6] <= 1, first, 2.0)
    tones = np.exp(np.linspace(math.log(lo), 0, 513)).astype(np.float32)
    return first, last, np.stack([_lift_weight(lo, hi, tones, 2 ** level, min_slope)
                                  for level in first + (last - first) * np.linspace(0, 1, 65) ** 2])


def _fill_weight(lo, hi, x, fill, min_slope):
    """Share of ``fill`` (stops, per pixel) withheld at lifted luminance ``x``, and the pixels slowed."""
    weight, fades = _smooth(lo, hi, x), _fill_fades(lo, hi, min_slope)
    if fades is None:
        return weight, 0
    first, last, table = fades
    slowed = (fill > first) & (x > lo) & (x < 1)
    row = np.sqrt(np.minimum((fill[slowed] - first) / (last - first), 1)) * 64
    column = (1 - np.log(x[slowed]) / math.log(lo)) * 512
    r, c = np.minimum(row.astype(np.intp), 63), np.clip(column.astype(np.intp), 0, 511)
    row, column = row - r, column - c
    weight[slowed] = ((1 - row) * ((1 - column) * table[r, c] + column * table[r, c + 1])
                      + row * ((1 - column) * table[r + 1, c] + column * table[r + 1, c + 1]))
    return weight, int(slowed.sum())


# The exposure and shadow lifts are withheld near bright areas, judged by a blurred
# luminance. Beside a bright sky that blur reached far into a backlit person and left a dark
# band along the outline. Across very strong edges the mask now follows the pixel's own
# side: from one stop of local spread it starts to, at two stops it does fully. Everywhere
# else the blur is used unchanged.
EDGE_POLICY = "edge-aware-lift-mask-v1"
EDGE_VARIANCE = (1.0, 4.0)  # squared stops
EDGE_FLOOR = 0.004  # noise below this luminance is no edge


def _surround(luminance, sigma_px, gaussian, keep_edges):
    """Luminance around each pixel, never below the pixel's own."""
    blurred = gaussian(luminance, sigma_px)
    if keep_edges:
        stops = np.log2(np.maximum(luminance, np.float32(EDGE_FLOOR)))
        mean = gaussian(stops, sigma_px)
        edge = _smooth(*EDGE_VARIANCE, gaussian(stops * stops, sigma_px) - mean * mean)
        del stops, mean
        if edge.any():
            edge = np.clip(gaussian(edge.astype(np.float32), sigma_px), 0, 1)
            blurred = np.where(edge > 0, np.power(np.maximum(blurred, 1e-6), 1 - edge)
                               * np.power(np.maximum(luminance, 1e-6), edge), blurred).astype(np.float32)
    return np.maximum(blurred, luminance)


def apply_look(rgb, params: dict, *, reference_median=None, faces=(),
               matte=None, shadow_denoise=None, regional_chroma=None,
               audit_chroma_stage=False,
               protect_people=False, face_reference=False, scene_labels=None,
               colour_operations=None, face_camera=None,
               keep_midtones=None) -> tuple[np.ndarray, dict]:
    """``rgb``: encoded sRGB, uint16 or float in [0,1], HxWx3. Returns (uint16 sRGB, audit).

    ``faces``: boxes ``{x, y, w, h}`` in image pixels (see :mod:`faces`); dark faces are
    lifted toward ``face_target`` inside a feathered ellipse, never their bright pixels.
    ``matte``: optional person matte in [0, 1] at any resolution (see :mod:`matte`); when
    given, feathering is bounded by the resized matte: it cannot add support outside
    that matte or increase its alpha. This does not correct errors in the matte itself.
    ``shadow_denoise``: optional complete SHADOW_DENOISE_V1 recipe; None keeps the
    existing look. Runs after legacy chroma smoothing and before contrast/clarity.
    ``regional_chroma``: an explicit complete frozen v2 recipe replaces legacy
    chroma smoothing at the same stage. None preserves the existing path.
    ``audit_chroma_stage``: opt in to stage-input hashes and a lightness check,
    including on the legacy path, for paired experimental comparisons. These
    opt-ins do not decide which photographs or ISO tiers should use v2.
    With protect_people, exclude people from the sky adjustment and limit
    face vibrance to the vivid reference strength after local chroma smoothing.
    It also fits colours to the gamut continuously (``GAMUT_POLICY``).
    ``keep_midtones``: keep midtone contrast under a large exposure gain
    (``LIFT_POLICY``) and under the face fill light (``FILL_POLICY``), and keep the lift
    even up to strong edges (``EDGE_POLICY``); None follows
    ``protect_people``. A separate full-image vivid reference for a protected look
    needs True, so that both share one exposure.
    Scene labels constrain sky effects and protect saturated background and clothing.
    ``face_camera``: optional ``camera_lab`` for :func:`_face_lift`; it confirms a
    non-skin face skip against the aligned camera JPEG.
    """
    from .shadow_denoise import denoise_shadows, validate_shadow_denoise

    gaussian, to_lab, to_linear = (_gauss, _to_lab, _to_linear) if colour_operations is None else (
        colour_operations.gaussian, colour_operations.to_lab, colour_operations.to_linear)
    params = validate_look(params)
    if type(protect_people) is not bool:
        raise TypeError("protect_people must be a bool")
    if keep_midtones is None:
        keep_midtones = protect_people
    elif type(keep_midtones) is not bool:
        raise TypeError("keep_midtones must be a bool or None")
    shadow_denoise = validate_shadow_denoise(shadow_denoise)
    regional_chroma = validate_regional_chroma(regional_chroma)
    if type(audit_chroma_stage) is not bool:
        raise TypeError("audit_chroma_stage must be a bool")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
        raise ValueError("HxWx3 RGB image required")
    if rgb.dtype == np.uint16:
        scale = 1 / 65535
    elif rgb.dtype in (np.float32, np.float64) and np.isfinite(rgb).all():
        scale = 1.0
    else:
        raise ValueError("uint16 or finite float RGB required")
    height, width = rgb.shape[:2]
    long_side = max(height, width)
    sky_exclusion = face_exclusion = people_audit = None
    if protect_people:
        from .people_colour import colour_exclusion
        faces = list(faces)
        sky_exclusion, face_exclusion, people_audit = colour_exclusion(
            rgb.shape, faces, matte, scene_labels)
    scene = None
    if scene_labels is not None:
        if not protect_people:
            raise ValueError("scene sky requires person and face protection")
        from .scene_sky import SKY_STRENGTH, VIBRANCE_REDUCTION, scene_masks

        scene = scene_masks(scene_labels, rgb.shape, matte, rgb, scale)
        people_audit["scene_sky"] = scene["audit"]

    def linear_strip(r0, r1):
        return srgb_decode(np.clip(rgb[r0:r1].astype(np.float32) * np.float32(scale), 0, 1))

    luminance = np.empty((height, width), np.float32)
    for r0 in range(0, height, STRIP):
        luminance[r0:r0 + STRIP] = linear_strip(r0, r0 + STRIP) @ LUMA
    median = float(np.median(luminance[::4, ::4]))
    if reference_median is None:
        gain = 1.0
    else:
        if not _finite(reference_median) or not 0 < reference_median < 1:
            raise ValueError("reference median luminance must be in (0, 1)")
        gain = float(np.clip(reference_median / max(median, 1e-4), 1.0, params["max_gain"]))
    lo, hi = params["lift_protect"]
    # Masks use max(blurred, own) luminance: a bright pixel next to a dark region (sky
    # beside a backlit head) is never lifted, which keeps halos out of the bright side.
    region = _surround(luminance, params["lift_sigma"] * long_side, gaussian, keep_midtones)
    lift = np.power(np.float32(gain), 1 - _lift_weight(
        lo, hi, region * gain, gain, LIFT_MIN_SLOPE if keep_midtones else None)).astype(np.float32)
    s0, s1 = params["shadow_range"]
    region = _surround(luminance, params["shadow_sigma"] * long_side, gaussian, keep_midtones)
    lift *= np.exp2(np.float32(params["shadow_lift_ev"]) * (1 - _smooth(s0, s1, region * lift)))
    del region
    def core_lab(y0, y1, x0, x1):
        return _to_lab(srgb_decode(np.clip(rgb[y0:y1, x0:x1].astype(np.float32) * np.float32(scale), 0, 1)))

    face_plane, face_records = _face_lift(luminance * lift, list(faces), params, core_lab, face_camera)
    if face_plane is not None and matte is not None:
        import cv2
        matte = np.asarray(matte, dtype=np.float32)
        if matte.ndim != 2 or not np.isfinite(matte).all() or matte.min() < 0 or matte.max() > 1:
            raise ValueError("person matte must be a finite 2-D array in [0, 1]")
        full = cv2.resize(matte, (width, height), interpolation=cv2.INTER_LINEAR)
        # Blur inward only. Ordinary Gaussian feathering gives nonzero support to
        # zero-alpha background pixels, producing a bright rim beside dark subjects.
        np.minimum(full, gaussian(full, params["matte_feather"] * long_side), out=full)
        face_plane *= full
        del full
    fill_slowed = 0
    if face_plane is not None:
        b0, b1 = params["face_protect"]
        if keep_midtones:
            for r0 in range(0, height, STRIP):
                rows = slice(r0, r0 + STRIP)
                weight, slowed = _fill_weight(b0, b1, luminance[rows] * lift[rows], face_plane[rows],
                                              LIFT_MIN_SLOPE)
                lift[rows] *= np.exp2(face_plane[rows] * (1 - weight))
                fill_slowed += slowed
        else:
            lift *= np.exp2(face_plane * (1 - _smooth(b0, b1, luminance * lift)))
        del face_plane
    shoulder = np.float32(params["shoulder"])
    # Map [shoulder, peak lifted luminance] onto [shoulder, 1] with 1-(1-x)^p, p chosen so
    # the slope stays 1 at the shoulder. If nothing is lifted past 1, p=1: identity.
    peak = max(float((luminance * lift).max()), 1.0)
    power = np.float32((peak - shoulder) / (1 - shoulder))

    def toned_lab(r0, r1):
        linear = linear_strip(r0, r1) * lift[r0:r1, :, None]
        y = linear @ LUMA
        x = np.clip((y - shoulder) / np.float32(peak - shoulder), 0, 1)
        compressed = np.where(y < shoulder, y, shoulder + (1 - shoulder) * (1 - (1 - x) ** power))
        linear *= (compressed / np.maximum(y, 1e-6))[..., None]
        return to_lab(linear)

    lightness = np.empty((height, width), np.float32)
    chroma_ab = np.empty((height, width, 2), np.float32)
    for r0 in range(0, height, STRIP):
        strip = toned_lab(r0, r0 + STRIP)
        lightness[r0:r0 + STRIP] = strip[..., 0]
        chroma_ab[r0:r0 + STRIP] = strip[..., 1:]
    stage_audit = None
    if regional_chroma is not None or audit_chroma_stage:
        stage_audit = {"input_ab_sha256": hashlib.sha256(memoryview(chroma_ab)).hexdigest(),
                       "input_L_sha256": hashlib.sha256(memoryview(lightness)).hexdigest()}
    regional_audit = None
    if regional_chroma is None:
        overrides = {} if colour_operations is None else {"gaussian": gaussian}
        denoise_change = _denoise_chroma(chroma_ab, lightness, params, long_side, **overrides)
    else:
        from .regional_chroma import denoise_regional

        filtered, regional_audit = denoise_regional(
            chroma_ab, lightness, params["chroma_denoise_sigma"] * long_side,
            params["chroma_denoise_threshold"], cell=regional_chroma["cell"],
            strip_rows=regional_chroma["strip_rows"])
        chroma_ab[:] = filtered
        del filtered
        denoise_change = regional_audit["mean_absolute_change"]
        regional_audit = {**regional_audit, "parameters": regional_chroma, **stage_audit}
    if stage_audit is not None:
        after_lightness = hashlib.sha256(memoryview(lightness)).hexdigest()
        if after_lightness != stage_audit["input_L_sha256"]:
            raise ValueError("chroma denoising changed stage lightness")
        stage_audit.update(output_L_sha256=after_lightness, lightness_unchanged=True)
        if regional_audit is not None:
            regional_audit["lightness_unchanged"] = True
    noise_audit = None
    if shadow_denoise is not None:
        lightness, chroma_ab, noise_audit = denoise_shadows(
            lightness, chroma_ab, luminance, shadow_denoise)
    base = gaussian(lightness, params["clarity_sigma"] * long_side)
    cloud_base = gaussian(lightness, params["cloud_sigma"] * long_side)
    # The retained L plane also avoids recomputing the exposure/OKLab transform
    # in the output pass. Without denoising these are the exact same float32 values.

    out = np.empty((height, width, 3), np.uint16)
    stats = {"gamut_mapped": 0, "sky_weight": 0.0, "vibrance_weight": 0.0}
    def finish_region(region, params, stats, protected):
        light = lightness[region]
        a, b = chroma_ab[region][..., 0], chroma_ab[region][..., 1]
        pivot, (fade0, fade1) = params["contrast_pivot"], params["contrast_highlight_fade"]
        n0, n1 = params["neutral_chroma"]
        q0, q1 = params["saturated_chroma"]
        c0, c1 = params["sky_chroma"]
        l0, l1 = params["sky_lightness"]
        span = max(pivot, 1 - pivot)
        bell = 1 - np.clip(np.abs(light - pivot) / span, 0, 1) ** 2
        light = light + params["contrast"] * (light - pivot) * bell * (1 - _smooth(fade0, fade1, light))
        detail = np.clip(light - base[region], -params["clarity_clip"], params["clarity_clip"])
        # Cloud structure: large-radius local contrast in the highlights, mostly by darkening
        # (positive detail at 40%) so bright clouds gain shape without clipping.
        cloud = np.clip(light - cloud_base[region], -0.1, 0.1)
        cloud = np.where(cloud < 0, cloud, 0.4 * cloud)
        if scene is not None and protected:
            detail *= scene["detail"][region]
            cloud *= scene["sky"][region] * scene["detail"][region]
        light = light + params["cloud_clarity"] * cloud * _smooth(*params["cloud_lightness"], light)
        chroma = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a)) % 360
        skin = (_hue_weight(hue, params["skin_hue"], params["skin_width"], params["skin_core"])
                * _smooth(0.02, 0.05, chroma) * (1 - _smooth(*params["skin_chroma_max"], chroma)))
        light = light + (params["clarity"] * detail * (1 - _smooth(fade0, fade1, light))
                         * (1 - params["clarity_skin_keep"] * skin))
        vib = (params["vibrance"] * _smooth(n0, n1, chroma) * (1 - _smooth(q0, q1, chroma))
               * (1 - params["skin_keep"] * skin) * _smooth(0.08, 0.23, light))
        sky = (_hue_weight(hue, params["sky_hue"], params["sky_width"])
               * _smooth(c0, c1, chroma) * _smooth(l0, l1, light))
        if protected:
            sky *= 1 - sky_exclusion[region]
            if params["vibrance"] > 0.55:
                vib *= 1 - (1 - 0.55 / params["vibrance"]) * face_exclusion[region]
            if scene is not None:
                sky *= scene["sky"][region] * SKY_STRENGTH
                background = (1 - scene["sky_colour"][region]) * (1 - face_exclusion[region])
                vib *= 1 - VIBRANCE_REDUCTION * _smooth(0.065, 0.16, chroma) * background
                clothing = scene["clothing"][region] * background
                vib *= 1 - clothing * (1 - _smooth(0.05, 0.07, chroma))
        boost = 1 + vib + params["sky"] * params["sky_boost"] * sky
        if scene is not None and protected:
            cool = _hue_weight(hue, 222.0, 82.0, 38.0)
            pale_surface = (scene["facade"][region] * cool * _smooth(0.006, 0.018, chroma)
                            * (1 - _smooth(0.067, 0.11, chroma)))
            boost *= 1 - background * (0.38 * pale_surface + 0.21 * scene["grass"][region])
            facade_cap = np.where((hue > 18) & (hue < 128), 0.106, 0.151)
            after = chroma * boost
            excess_facade = scene["facade"][region] * np.maximum(after - facade_cap, 0) * 0.66
            blue = _hue_weight(hue, params["sky_hue"], params["sky_width"])
            excess_sky = scene["sky"][region] * blue * np.maximum(after - 0.095, 0) * 0.80
            boost -= (background * excess_facade + excess_sky) / np.maximum(chroma, 1e-5)
        light = light - params["sky"] * params["sky_darken"] * sky
        lab = np.stack([light, a * boost, b * boost], axis=-1)
        stats["sky_weight"] += float(sky.sum())
        stats["vibrance_weight"] += float(vib.sum())
        if protected:
            linear, moved = _fit_gamut(lab, to_linear)
            stats["gamut_mapped"] += moved
            return np.rint(srgb_encode(linear) * 65535).astype(np.uint16)
        for _ in range(8):
            linear = to_linear(lab)
            bad = (linear < -1e-4).any(-1) | (linear > 1 + 1e-4).any(-1)
            if not bad.any():
                break
            if _ == 0:
                stats["gamut_mapped"] += int(bad.sum())
            lab[bad, 1:] *= np.float32(0.85)
        else:
            # The last exhausted iteration still changed lab; a break did not.
            linear = to_linear(lab)
        return np.rint(srgb_encode(linear) * 65535).astype(np.uint16)

    if face_reference and faces:
        from time import perf_counter

        from .people_colour import face_region, finish_face_patches

        started = perf_counter()
        vivid = LOOK_PRESETS["vivid"]
        # All stages before contrast and clarity must be identical to vivid.
        local = {"contrast", "clarity", "sky", "vibrance"}
        if any(params[k] != vivid[k] for k in vivid.keys() - local):
            raise ValueError("face reference requires shared upstream vivid parameters")
        references = []
        ref_stats = dict(stats)
        for face in faces:
            region = face_region(out.shape, face)
            references.append(finish_region(region, vivid, ref_stats, False))
        reference_seconds = perf_counter() - started
    if protect_people:
        import cv2

        # Estimate the skin region from neighbouring colour, so isolated blue
        # pixels in a cheek participate while lips and coloured edges stay sharp.
        for face in faces:
            x, y, w, h = (float(face[key]) for key in ("x", "y", "w", "h"))
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(width, int(np.ceil(x+w))), min(height, int(np.ceil(y+h)))
            patch = chroma_ab[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            smooth = np.stack([cv2.medianBlur(np.ascontiguousarray(patch[..., i]), 3)
                               for i in range(2)], axis=-1)
            hue = np.degrees(np.arctan2(smooth[..., 1], smooth[..., 0])) % 360
            skin = _hue_weight(hue, params["skin_hue"], params["skin_width"], params["skin_core"])
            delta = smooth - patch
            patch += (0.65 * skin[..., None]) * np.clip(delta, -0.02, 0.02)
        people_audit.update(vibrance="face strength capped at 0.55", extra_denoising=True)
    for r0 in range(0, height, STRIP):
        region = np.s_[r0:r0 + STRIP, :]
        out[region] = finish_region(region, params, stats, protect_people)
    if face_reference and faces:
        started = perf_counter()
        finish_face_patches(out, references, faces, face_exclusion if scene is not None else None)
        reference_seconds += perf_counter() - started
        people_audit["reference_seconds"] = reference_seconds
    pixels = height * width
    audit = {"look_version": 1, "input_median_luminance": round(median, 6),
             "reference_median_luminance": None if reference_median is None
             else round(float(reference_median), 6),
             "exposure_gain": round(gain, 6),
             "gamut_mapped_fraction": round(stats["gamut_mapped"] / pixels, 6),
             "mean_sky_weight": round(stats["sky_weight"] / pixels, 6),
             "mean_vibrance_weight": round(stats["vibrance_weight"] / pixels, 6),
             "faces": face_records, "matte_used": matte is not None and bool(face_records),
             "matte_support_policy": "bounded-resized-matte-v1",
             "chroma_denoise_mean_change": round(denoise_change, 6),
             "quality_approved": False}
    if noise_audit is not None:
        audit["shadow_denoise"] = noise_audit
    if keep_midtones:
        fade = _lift_fade(lo, hi, gain, LIFT_MIN_SLOPE)
        audit["exposure_lift"] = {"policy": LIFT_POLICY, "min_slope": LIFT_MIN_SLOPE,
                                  "fade_end": round(hi if fade is None else fade[6], 6)}
        audit["face_fill"] = {"policy": FILL_POLICY, "min_slope": LIFT_MIN_SLOPE,
                              "slowed_pixels": fill_slowed}
        audit["lift_edges"] = {"policy": EDGE_POLICY}
    if people_audit is not None:
        audit["people_colour_protection"] = people_audit
    if regional_audit is not None:
        audit["regional_chroma"] = regional_audit
    if audit_chroma_stage:
        audit["chroma_stage"] = stage_audit
    return out, audit
