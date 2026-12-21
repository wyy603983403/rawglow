"""Rotate vivid colours toward the hue of the aligned camera JPEG."""

import cv2
import numpy as np

from .background_chroma import _shared_alignment
from .clothing_colour import AlignmentError, in_gamut_linear, oklab
from .look import STRIP, _smooth, srgb_encode
from .people_colour import camera_skin_pixels, face_region
from .scene_sky import accepted_sky

POLICY = "camera-jpeg-vivid-hue-v1"
FIELD_EDGE = 1600
CAMERA_CHROMA = (0.04, 0.08)
MASTER_CHROMA = (0.03, 0.06)
SHIFT_FADE_DEG = (35.0, 50.0)
NOISE_SIGMA = 1.5
FIELD_SIGMA = 3.0
AGREEMENT = (0.5, 0.9)
MIN_ROTATION_DEG = 0.5
SECTORS = 12


def _blur(values, sigma):
    return cv2.GaussianBlur(values, (0, 0), sigma)


def _field(master, camera, warp, labels, faces):
    """Signed hue rotation in radians on a small copy of the photograph."""
    height, width = master.shape[:2]
    scale = min(1.0, FIELD_EDGE / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    sx, sy = size[0] / width, size[1] / height
    shrink = np.float64([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    matrix = (shrink @ np.vstack((warp, (0, 0, 1))))[:2]
    reference = cv2.warpAffine(camera, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(camera.shape[:2], np.uint8), matrix, size, flags=cv2.INTER_NEAREST) != 0
    current = cv2.resize(master, size, interpolation=cv2.INTER_AREA)
    cam = oklab(reference, 255)
    cur = oklab(current, 65535)
    del reference, current
    for lab in (cam, cur):
        lab[..., 1] = _blur(lab[..., 1], NOISE_SIGMA)
        lab[..., 2] = _blur(lab[..., 2], NOISE_SIGMA)
    camera_hue = np.arctan2(cam[..., 2], cam[..., 1])
    shift = (camera_hue - np.arctan2(cur[..., 2], cur[..., 1]) + np.pi) % (2 * np.pi) - np.pi
    blocked = ~valid | camera_skin_pixels(cam)
    sky, _ = accepted_sky(labels)
    blocked |= cv2.resize(sky, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    for face in faces:
        region = face_region(master.shape, face)
        rows, cols = (slice(int(np.floor(s.start * f)), int(np.ceil(s.stop * f)))
                      for s, f in zip(region, (sy, sx)))
        blocked[rows, cols] = True
    weight = _smooth(*CAMERA_CHROMA, np.hypot(cam[..., 1], cam[..., 2]))
    weight *= _smooth(*MASTER_CHROMA, np.hypot(cur[..., 1], cur[..., 2]))
    weight[blocked] = 0
    # A neighbourhood whose vivid pixels mostly disagree by more than the fade
    # is a registration error or a deliberate change, so none of it is turned.
    agreed = weight * (1 - _smooth(*np.radians(SHIFT_FADE_DEG), np.abs(shift)))
    weight = agreed * _smooth(*AGREEMENT, _blur(agreed, FIELD_SIGMA) / np.maximum(_blur(weight, FIELD_SIGMA), 1e-6))
    spread = _blur(weight, FIELD_SIGMA)
    rotation = _blur(weight * shift, FIELD_SIGMA) / np.maximum(spread, 1e-6)
    rotation *= np.maximum(weight, spread) * _blur(1 - blocked.astype(np.float32), NOISE_SIGMA)
    rotation[blocked | (spread < 1e-4)] = 0
    sector = (np.degrees(camera_hue) % 360 // (360 / SECTORS)).astype(np.int64)
    active = weight > 0.5
    counts = np.bincount(sector[active], minlength=SECTORS)
    sums = np.bincount(sector[active], weights=np.degrees(shift[active]), minlength=SECTORS)
    sectors = {f"{int(i * 360 / SECTORS):03d}": {"field_pixels": int(n), "mean_camera_minus_master_deg": float(s / n)}
               for i, (n, s) in enumerate(zip(counts, sums)) if n}
    return rotation.astype(np.float32), (sx, sy), sectors


def _rotate(pixels, angle):
    lab = oklab(pixels, 65535)
    angle = angle * _smooth(*MASTER_CHROMA, np.hypot(lab[:, 1], lab[:, 2]))
    cos, sin = np.cos(angle), np.sin(angle)
    a, b = lab[:, 1].copy(), lab[:, 2].copy()
    lab[:, 1] = a * cos - b * sin
    lab[:, 2] = a * sin + b * cos
    return np.rint(srgb_encode(in_gamut_linear(lab)) * 65535).astype(np.uint16)


def finish_camera_hue(master, labels, faces, reference, *, sky, clothing):
    """Correct vivid hues in place after either look backend; skin, faces and sky keep their pixels."""
    audit = {"policy": POLICY, "camera_chroma_ramp": list(CAMERA_CHROMA), "shift_fade_deg": list(SHIFT_FADE_DEG),
             "eligible_pixels": 0, "changed_pixels": 0}
    try:
        camera = reference()
        warp, alignment = _shared_alignment(camera, master, sky, clothing)
    except AlignmentError as error:
        return {**audit, "status": "no_reference", "reason": str(error)}
    rotation, (sx, sy), sectors = _field(master, camera, warp, labels, faces)
    audit = {**audit, **alignment, "sectors": sectors}
    threshold = np.radians(MIN_ROTATION_DEG)
    if not (np.abs(rotation) > threshold).any():
        return {**audit, "status": "no_vivid_shift"}
    height, width = master.shape[:2]
    protected = np.zeros((height, width), bool)
    for face in faces:
        protected[face_region(master.shape, face)] = True
    total = peak = 0.0
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        grow = np.float64([[1 / sx, 0, (1 / sx - 1) / 2], [0, 1 / sy, (1 / sy - 1) / 2 - top]])
        angles = cv2.warpAffine(rotation, grow, (width, bottom - top), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        rows, cols = np.nonzero((np.abs(angles) > threshold) & ~protected[top:bottom])
        if len(rows) == 0:
            continue
        block = master[top:bottom]
        original = block[rows, cols]
        picked = angles[rows, cols]
        updated = _rotate(original, picked)
        block[rows, cols] = updated
        audit["eligible_pixels"] += len(rows)
        audit["changed_pixels"] += int(np.count_nonzero(np.any(updated != original, axis=1)))
        total += float(np.abs(picked).sum(dtype=np.float64))
        peak = max(peak, float(np.abs(picked).max()))
    return {**audit, "status": "applied" if audit["changed_pixels"] else "no_vivid_shift",
            "mean_rotation_deg": float(np.degrees(total / max(audit["eligible_pixels"], 1))),
            "max_rotation_deg": float(np.degrees(peak))}
