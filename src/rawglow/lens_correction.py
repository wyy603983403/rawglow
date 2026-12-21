"""lens_correction.py — Tier L: camera + lens optical correction.

Runs right after RAW decode (before any tone/color model). The legacy path
does not establish the input transfer function. Steps are best-effort: if the
lensfun DB / EXIF / a lookup is missing, that step is skipped and the
image passes through, so the studio pipeline never hard-fails here.

Steps:
  1. EXIF parse          — Make / Model / Lens / Focal / Aperture / ISO.
  2. Lensfun geometric   — undistort (barrel/pincushion).
  3. Lensfun subpixel    — lateral chromatic aberration (TCA).
  4. Lensfun vignetting  — radial light falloff compensation.
  5. Hot-pixel / stuck-pixel detection + heal.
  6. (demosaic + highlight are RAW-stage knobs surfaced via render_raw,
     not here — see studio_pipeline.)

Legacy entrypoints use uint8 RGB. correct_all_float preserves float32 [0,1]
and defers vignetting until the transfer function is verified.
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    import lensfunpy as _lf
except Exception:  # optional dep
    _lf = None
try:
    import exifread as _exifread
except Exception:
    _exifread = None


# ── EXIF ───────────────────────────────────────────────────────────────
def _rat(v):
    """exifread returns IfdTag objects; the numeric value lives in
    .values[0] as a Ratio (num/den). Unwrap both layers."""
    try:
        vals = getattr(v, "values", None)
        if vals:
            v = vals[0]
        if hasattr(v, "num") and hasattr(v, "den"):
            d = float(v.den)
            return float(v.num) / d if d else 0.0
        return float(v)
    except Exception:
        return 0.0


def read_exif(path: str) -> dict:
    """Parse EXIF from a RAW/JPEG/TIFF. Returns a dict with whatever it
    could find; missing fields are None. ARW is TIFF-structured so
    exifread handles it; falls back to rawpy.imgdata.other."""
    out = {"make": None, "model": None, "lens": None,
           "focal_mm": None, "aperture": None, "iso": None}
    tags = {}
    if _exifread is not None:
        try:
            with open(path, "rb") as f:
                # NOTE: do NOT pass stop_tag — it makes exifread stop at that
                # tag, truncating FocalLength/FNumber/ISO which come later.
                tags = _exifread.process_file(f, details=False)
        except Exception:
            tags = {}
    _get = lambda *keys: next((tags[k] for k in keys if k in tags), None)

    def _s(v):
        return str(v).strip() if v is not None else None

    out["make"] = _s(_get("Image Make", "Make"))
    out["model"] = _s(_get("Image Model", "Model"))
    out["lens"] = _s(_get("EXIF LensModel", "LensModel"))
    fl = _get("EXIF FocalLength", "FocalLength")
    if fl is not None:
        out["focal_mm"] = _rat(fl)
    fn = _get("EXIF FNumber", "FNumber")
    if fn is not None:
        out["aperture"] = _rat(fn)
    iso = _get("EXIF ISOSpeedRatings", "PhotographicSensitivity", "ISOSpeedRatings")
    if iso is not None:
        out["iso"] = _rat(iso)

    # rawpy fallback for anything still missing (covers lens name on some bodies).
    if out["lens"] is None or out["focal_mm"] in (None, 0.0):
        try:
            import rawpy  # noqa: WPS433
            r = rawpy.imread(path)
            o = r.imgdata.other
            if out["focal_mm"] in (None, 0.0) and getattr(o, "focal_len", 0):
                out["focal_mm"] = float(o.focal_len)
            if out["aperture"] in (None, 0.0) and getattr(o, "aperture", 0):
                out["aperture"] = float(o.aperture)
            if out["iso"] is None and getattr(o, "iso_speed", 0):
                out["iso"] = float(o.iso_speed)
            if out["make"] is None and getattr(o, "maker_index", None) is not None:
                pass
        except Exception:
            pass
    if any(out[key] in (None, 0.0) for key in out):
        _fill_from_exiftool(path, out)
    return out


_EXIFTOOL_KEYS = {"make": "Make", "model": "Model", "lens": "LensModel",
                  "focal_mm": "FocalLength", "aperture": "FNumber", "iso": "ISO"}


def _fill_from_exiftool(path: str, out: dict) -> None:
    """Fill fields exifread and LibRaw left empty (CR3, RAF, RW2 and others) from exiftool."""
    import json
    import shutil
    import subprocess

    binary = shutil.which("exiftool")
    if binary is None:
        return
    try:
        result = subprocess.run(
            [binary, "-j", "-n", *(f"-{tag}" for tag in _EXIFTOOL_KEYS.values()), path],
            check=True, capture_output=True, text=True, timeout=60)
        record = json.loads(result.stdout)[0]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return
    for key, tag in _EXIFTOOL_KEYS.items():
        value = record.get(tag)
        if out[key] not in (None, 0.0) or value in (None, ""):
            continue
        if key in ("make", "model", "lens"):
            out[key] = str(value).strip() or None
        else:
            try:
                number = float(str(value).split()[0])
            except ValueError:
                continue
            if number > 0:
                out[key] = number


# ── lensfun lookup ─────────────────────────────────────────────────────
def _find_lensfun_modifier(exif: dict, w: int, h: int, *, pixel_format=np.uint8):
    """Return (Modifier, focal, aperture) or None if lensfun unavailable
    or the camera/lens couldn't be matched in the DB."""
    if _lf is None or not exif.get("make") or not exif.get("model"):
        return None
    try:
        db = _lf.Database()
        cams = db.find_cameras(exif["make"], exif["model"])
        if not cams:
            return None
        cam = cams[0]
        lens_name = exif.get("lens") or ""
        # lens name often embeds maker ("Sony FE 50mm F1.8"); lensfun
        # find_lenses wants (cam, lens_maker_hint, lens_model). Try a few.
        lens = None
        for hint in (lens_name.split()[0] if lens_name else None, None, ""):
            try:
                cands = db.find_lenses(cam, hint, lens_name)
                if cands:
                    lens = cands[0]
                    break
            except Exception:
                continue
        if lens is None:
            return None
        focal = float(exif.get("focal_mm") or 50.0)
        aperture = float(exif.get("aperture") or 0.0) or None
        mod = _lf.Modifier(lens, cam.crop_factor, w, h)
        # lensfunpy 1.18: pixel_format takes a numpy dtype (not an enum),
        # flags=-1 means "all corrections enabled". focus distance unknown —
        # assume a portrait working distance (2 m).
        mod.initialize(focal, aperture, distance=2.0,
                       pixel_format=pixel_format, scale=1.0, flags=-1)
        return mod, focal, aperture
    except Exception:
        return None


def correct_lens(rgb_u8: np.ndarray, exif: dict | None = None, *,
                 do_distortion: bool = True, do_tca: bool = True,
                 do_vignette: bool = True, verbose: bool = True):
    """Apply lensfun distortion + TCA + vignetting. If lensfun or the
    lens can't be identified, returns the image unchanged (copy)."""
    out = rgb_u8.copy()
    if exif is None or _lf is None:
        return out
    H, W = out.shape[:2]
    found = (_find_lensfun_modifier(exif, W, H, pixel_format=np.float32)
             if out.dtype == np.float32 else _find_lensfun_modifier(exif, W, H))
    if found is None:
        if verbose:
            print(f"  lens: no lensfun match for "
                  f"{exif.get('make')}/{exif.get('model')} "
                  f"lens={exif.get('lens')!r} — skip")
        return out
    mod, focal, aperture = found
    ops = []

    # TCA (subpixel) — per-channel remap. apply_subpixel_distortion returns
    # an (H, W, 3, 2) coord array: [..., c, 0]=x, [..., c, 1]=y per channel.
    # None / empty => the lens has no TCA calibration.
    if do_tca:
        try:
            sub = mod.apply_subpixel_distortion()
            if sub is not None and getattr(sub, "size", 0):
                coords = np.asarray(sub)
                r = cv2.remap(out[..., 0], coords[..., 0, 0], coords[..., 0, 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                g = cv2.remap(out[..., 1], coords[..., 1, 0], coords[..., 1, 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                b = cv2.remap(out[..., 2], coords[..., 2, 0], coords[..., 2, 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                out = np.stack([r, g, b], axis=-1).astype(out.dtype)
                ops.append("TCA")
        except Exception as e:
            if verbose:
                print(f"  lens: TCA skipped ({e})")

    # Geometric distortion — single (H,W,2) coord map; remap all channels.
    if do_distortion:
        try:
            geom = mod.apply_geometry_distortion()
            if geom is not None and getattr(geom, "size", 0):
                coords = np.asarray(geom)
                out = cv2.remap(out, coords[..., 0], coords[..., 1],
                                cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
                ops.append("undistort")
        except Exception as e:
            if verbose:
                print(f"  lens: distortion skipped ({e})")

    # Vignetting — lensfun applies it IN PLACE on a uint8 (H,W,3) buffer via
    # apply_color_modification (returns True on success). Older lensfunpy used
    # apply_vignetting() returning a gain map; 1.18 dropped that path.
    if do_vignette:
        try:
            buf = np.array(out, dtype=out.dtype, order="C", copy=True)
            if mod.apply_color_modification(buf):
                out = buf
                ops.append("devignette")
        except Exception as e:
            if verbose:
                print(f"  lens: vignette skipped ({e})")

    if verbose and ops:
        print(f"  lens: {','.join(ops)}  ({exif.get('make')} "
              f"{exif.get('lens')} f={focal}mm f/{aperture})")
    return out


# Float path is separate so legacy uint8 hot-pixel rounding stays unchanged.
def _correct_lens_float_combined(rgb, exif, *, verbose=True):
    """One interpolation per channel using the full calibrated coordinate map.

    Lensfun strip-coordinate generation did not match full-map output in real
    calibration tests, so coordinate tiling is deliberately not used here.
    Missing calibration is a no-op; invalid maps fail explicitly.
    """
    h, w = rgb.shape[:2]
    found = (_find_lensfun_modifier(exif, w, h, pixel_format=np.float32)
             if exif is not None and _lf is not None else None)
    if found is None:
        if verbose:
            print("  float lens: calibration unavailable — skip")
        return rgb.copy()
    mod, _, _ = found
    coords = mod.apply_subpixel_geometry_distortion()
    if coords is None:
        if verbose:
            print("  float lens: combined calibration unavailable — skip")
        return rgb.copy()
    coords = np.asarray(coords)
    if coords.shape != (h, w, 3, 2) or coords.dtype != np.float32:
        raise ValueError("invalid combined lens coordinate map")
    for top in range(0, h, 64):
        if not np.isfinite(coords[top:top+64]).all():
            raise ValueError("invalid combined lens coordinate map")
    out = np.empty_like(rgb)
    for channel in range(3):
        source = np.ascontiguousarray(rgb[..., channel])
        for top in range(0, h, 64):
            count = min(64, h-top)
            strip = coords[top:top+count]
            out[top:top+count, :, channel] = cv2.remap(
                source, strip[..., channel, 0], strip[..., channel, 1],
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if verbose:
        print("  float lens: combined TCA/geometry, single resampling")
    return out


def correct_all_float(rgb: np.ndarray, exif: dict | None = None, *,
                      hot_pixel_strength: float = 1.0, verbose: bool = True):
    """Preserve float32 samples through geometry and hot-pixel repair.

    Vignetting is deliberately disabled: decoded pixels are display-referred
    and their transfer function must be verified before linear-light gains.
    Lens lookup/calibration retains the existing best-effort behavior.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32:
        raise ValueError("expected HxWx3 float32 RGB")
    if min(rgb.shape[:2]) < 1:
        raise ValueError("image dimensions must be positive")
    if not np.isfinite(hot_pixel_strength) or not 0 <= hot_pixel_strength <= 1:
        raise ValueError("hot_pixel_strength must be in [0,1]")
    for top in range(0, rgb.shape[0], 64):
        rows = rgb[top:top+64]
        if not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows > 1):
            raise ValueError("expected finite RGB in [0,1]")
    out = _correct_lens_float_combined(rgb, exif, verbose=verbose)
    if hot_pixel_strength == 0:
        return out
    # Read from an immutable source with a one-row halo for each strip.
    # Most frames have no detected hot pixels: avoid another native-size copy.
    # Allocate lazily on first repair; all strips still read unchanged `out`.
    result = out
    for top in range(0, out.shape[0], 64):
        end = min(out.shape[0], top+64)
        lo, hi = max(0, top-1), min(out.shape[0], end+1)
        rows = np.ascontiguousarray(out[lo:hi])
        lum = rows.mean(axis=2)
        hot = lum - cv2.medianBlur(lum, 3) > 60.0/255.0
        if hot.any():
            if result is out:
                result = out.copy()
            med = cv2.medianBlur(rows, 3)
            repaired = rows.copy()
            repaired[hot] += hot_pixel_strength * (med[hot] - rows[hot])
            result[top:end] = repaired[top-lo:end-lo]
    return result


# ── Hot / stuck pixels ─────────────────────────────────────────────────
def remove_hot_pixels(rgb_u8: np.ndarray, strength: float = 1.0,
                      threshold: float = 60.0) -> np.ndarray:
    """Detect pixels that are much brighter than their median-neighbourhood
    (classic hot/stuck sites) and replace them with the median. Operates
    per-channel on luma. `strength` 0..1 gates how much of the heal is
    applied (1 = full replace)."""
    if strength <= 0:
        return rgb_u8
    f = rgb_u8.astype(np.float32)
    lum = f.mean(axis=2)
    med = cv2.medianBlur(lum.astype(np.uint8), 3).astype(np.float32)
    resid = lum - med
    # A hot pixel sticks out >threshold above a clean 3x3 median.
    hot = (resid > threshold)
    if not hot.any():
        return rgb_u8
    # Heal full RGB at those sites with a 3x3 median (channel-wise).
    med3 = np.stack([cv2.medianBlur(rgb_u8[..., c], 3)
                     for c in range(3)], axis=-1).astype(np.float32)
    m = (hot * strength)[..., None]
    out = f * (1 - m) + med3 * m
    return np.clip(out, 0, 255).astype(rgb_u8.dtype)


def correct_all(rgb_u8: np.ndarray, exif: dict | None = None, *,
                hot_pixel_strength: float = 1.0, verbose: bool = True):
    """Convenience: lens corrections + hot-pixel heal."""
    out = correct_lens(rgb_u8, exif, verbose=verbose)
    out = remove_hot_pixels(out, strength=hot_pixel_strength)
    return out
