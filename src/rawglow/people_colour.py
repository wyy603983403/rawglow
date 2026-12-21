"""Person/face support for opt-in N2 sky and vibrance protection.

No extra face/age model: use measured native boxes and the supplied MODNet alpha.
Face rectangles are fully protected; a smooth outward margin avoids box seams.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

POLICY = "rich-person-colour-n2b-v1"


def camera_skin_pixels(camera_lab):
    """Skin support in an aligned camera JPEG, in OKLab."""
    light, a, b = np.moveaxis(camera_lab, -1, 0)
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    return ((light > .27) & (light < .95) & (chroma > .024) & (chroma < .155)
            & (hue > 28) & (hue < 87))


def colour_exclusion(shape, faces, matte):
    height, width = shape[:2]
    face_mask = np.zeros((height, width), np.float32)
    for face in faces:
        x, y, w, h = (float(face[key]) for key in ("x", "y", "w", "h"))
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) < 4:
            raise ValueError("finite actual face boxes at least4px required")
        x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
        x1, y1 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
        if x0 >= x1 or y0 >= y1:
            raise ValueError("actual face box must intersect the canvas")
        feather = max(8.0, min(w, h) * 0.15)
        pad = math.ceil(feather)
        bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
        bx1, by1 = min(width, x1 + pad), min(height, y1 + pad)
        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        dx = np.maximum(np.maximum(x0 - xx, xx - (x1 - 1)), 0)
        dy = np.maximum(np.maximum(y0 - yy, yy - (y1 - 1)), 0)
        t = np.clip(np.sqrt(dx * dx + dy * dy) / feather, 0, 1)
        weight = 1 - t * t * (3 - 2 * t)
        np.maximum(face_mask[by0:by1, bx0:bx1], weight, out=face_mask[by0:by1, bx0:bx1])
    sky_mask = face_mask.copy()
    if matte is not None:
        alpha = np.asarray(matte, np.float32)
        if alpha.ndim != 2 or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
            raise ValueError("actual finite2D person alpha in[0,1] required")
        full = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
        t = np.clip((full - 0.005) / 0.045, 0, 1)
        np.maximum(sky_mask, t * t * (3 - 2 * t), out=sky_mask)
    return (
        sky_mask,
        face_mask,
        {
            "policy": POLICY,
            "sky": "zero for every face-box pixel and MODNet alpha>=.05; smooth ramp alpha.005..05 and outward face margin",
            "vibrance": "face strength capped at 0.55",
            "skin_parameters_changed": False,
            "extra_denoising": True,
            "age_inference": False,
            "faces": len(faces),
            "MODNet_supplied": matte is not None,
        },
    )


def finish_face_colour(out, reference, faces):
    """Match warm face chroma to vivid and attenuate residual cool speckles."""
    patches = [reference[face_region(out.shape, face)] for face in faces]
    return finish_face_patches(out, patches, faces)


def face_region(shape, face):
    h, w = shape[:2]
    x, y, fw, fh = [float(face[k]) for k in ("x", "y", "w", "h")]
    pad = max(8, int(0.15 * min(fw, fh)))
    return np.s_[max(0, int(y) - pad):min(h, int(np.ceil(y + fh)) + pad),
                 max(0, int(x) - pad):min(w, int(np.ceil(x + fw)) + pad)]


def finish_face_patches(out, references, faces):
    from . import look

    regions = [face_region(out.shape, face) for face in faces]
    originals = [out[region].copy() for region in regions]
    for region, orig, reference, f in zip(regions, originals, references, faces):
        x, y, fw, fh = [float(f[k]) for k in ("x", "y", "w", "h")]
        pad = max(8, int(0.15 * min(fw, fh)))
        ys, xs = region
        y0, y1, x0, x1 = ys.start, ys.stop, xs.start, xs.stop
        lab = look._to_lab(look.srgb_decode(orig.astype(np.float32) / 65535))
        ref = look._to_lab(look.srgb_decode(reference.astype(np.float32) / 65535))
        ab = lab[..., 1:].copy()
        base = cv2.GaussianBlur(ab, (0, 0), 1.6)
        # Blue or blue-violet deviations use both ab channels, never luminance.
        cool = np.clip((-ab[..., 1] + 0.001) / 0.012, 0, 1)
        den = ab + (base - ab) * (0.45 * cool[..., None])
        # Restore the A rendering for non-blue, warm skin and lip colours only.
        # A sky hue is far outside this sector. Feather outside the actual face.
        hue = np.degrees(np.arctan2(ref[..., 2], ref[..., 1])) % 360
        warm = np.clip((ref[..., 1] + 0.002) / 0.012, 0, 1) * np.clip(
            (ref[..., 2] + 0.003) / 0.012, 0, 1
        )
        warm = np.where((hue < 110) | (hue > 340), warm, 0)
        warm = np.maximum(
            warm,
            ((hue > 15) & (hue < 90) & (np.hypot(ref[..., 1], ref[..., 2]) > 0.016)).astype(
                np.float32
            ),
        )
        den += warm[..., None] * (ref[..., 1:] - den)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.maximum.reduce([x - xx, xx - (x + fw), y - yy, yy - (y + fh), np.zeros_like(xx)])
        weight = np.clip(1 - dist / pad, 0, 1).astype(np.float32)
        lab[..., 1:] += weight[..., None] * (den - lab[..., 1:])
        out[region] = np.rint(look.srgb_encode(look._to_linear(lab)) * 65535).astype(np.uint16)
    return out
