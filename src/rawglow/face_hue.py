"""Bring a yellow or blotchy face back toward the camera hue.

Following the camera everywhere would also copy its own yellow cast, so the
correction has a side: a face yellower than the camera moves back toward it, a
redder one moves toward it only up to YELLOW_LIMIT. Shifts are smooth over the
face, so lips and cheeks keep their own differences.

A backlit face is too dark and grey in the preview to give a hue, but lifting it
must not make it more saturated: more exposure scales OKLab lightness and chroma
alike, so there the camera's chroma for the new lightness is the limit. Averaged
over a patch of skin, even such a preview often still shows a clear skin hue; a
redder patch then moves toward it, never the other way.
"""

import cv2
import numpy as np

from .clothing_colour import WARM_HUES, camera_valid, in_gamut_linear, oklab
from .look import _smooth, srgb_encode
from .people_colour import OVAL_POLICY, camera_skin_pixels, face_oval, face_protection

POLICY = "camera-jpeg-face-hue-v3"
GRID = 160              # short side of a face while the shift is measured
PERSON_GRID = 1500      # long side of the photo while finding the person
MIN_CAMERA_FACE = 24    # preview pixels; smaller faces have no reliable colour
YELLOW_LIMIT = 50.0     # OKLab hue, degrees
STRENGTH = 0.85
CAMERA_CHROMA = (0.026, 0.040)  # a backlit face is nearly grey in the preview
MASTER_CHROMA = 0.024
COVERAGE = (0.05, 0.35)
SIGMA = 0.03            # of the short side
NOISE_SIGMA = 0.01
PATCH_EXCESS = 1.08     # chroma over the camera, relative to the rest of the face
PATCH_STRENGTH = 0.8
LIFTED = (1.05, 1.18)   # lightness over the camera: only lifted faces get these two steps
LIFTED_EXCESS = 1.2     # chroma over the camera at the same exposure; 1.05 left faces grey
LIFTED_FLOOR = 0.5
DIM_CHROMA = (0.009, 0.016)  # averaged camera chroma that still gives a hue
DIM_HUES = (15, 28, 75, 90)  # averaged camera hue that is skin and not a cast


def _lifted(cur, cam, seen, smooth):
    """Hue shift toward yellow and chroma factor for a lifted face that is nearly grey in the camera."""
    near = smooth(seen)
    total = np.maximum(near, 1e-4)
    light, a, b = (smooth(seen * cur[..., k]) / total for k in range(3))
    cam_light, cam_a, cam_b = (smooth(seen * cam[..., k]) / total for k in range(3))
    lift = light / np.maximum(cam_light, 1e-2)
    camera_chroma = np.hypot(cam_a, cam_b)
    limit = LIFTED_EXCESS * camera_chroma * lift
    factor = np.clip(limit / np.maximum(np.hypot(a, b), 1e-4), LIFTED_FLOOR, 1)
    weight = _smooth(*LIFTED, lift) * (1 - _smooth(*CAMERA_CHROMA, camera_chroma)) * _smooth(*COVERAGE, near)
    now, goal = np.arctan2(b, a), np.arctan2(cam_b, cam_a)
    shift = np.maximum(np.minimum(goal, np.radians(YELLOW_LIMIT)) - now, 0)
    h0, h1, h2, h3 = DIM_HUES
    goal = np.degrees(goal)
    trust = _smooth(*DIM_CHROMA, camera_chroma) * _smooth(h0, h1, goal) * (1 - _smooth(h2, h3, goal))
    return shift * weight * trust, 1 + (factor - 1) * weight


def _field(current, camera, valid, person, oval, size):
    """Hue rotation (radians) and chroma factor for one face on its small grid."""
    def smooth(x):
        return cv2.GaussianBlur(x.astype(np.float32), (0, 0), max(2.0, SIGMA * size))

    fine = max(1.0, NOISE_SIGMA * size)
    cur, cam = (cv2.GaussianBlur(x, (0, 0), fine) for x in (current, camera))
    hue = np.degrees(np.arctan2(cur[..., 2], cur[..., 1]))
    hue = (hue + 90) % 360 - 90
    a, b, c, d = WARM_HUES
    warm = _smooth(a, b, hue) * (1 - _smooth(c, d, hue))
    known = (camera_skin_pixels(cam) & valid & (np.hypot(cur[..., 1], cur[..., 2]) > MASTER_CHROMA)
             ) * person * warm * _smooth(*CAMERA_CHROMA, np.hypot(cam[..., 1], cam[..., 2]))
    near = smooth(known)
    total = np.maximum(near, 1e-4)
    ca, cb, ra, rb = (smooth(known * x) / total for x in (cur[..., 1], cur[..., 2], cam[..., 1], cam[..., 2]))
    now = np.arctan2(cb, ca)
    shift = (np.arctan2(rb, ra) - now + np.pi) % (2 * np.pi) - np.pi
    shift = np.where(shift > 0, np.minimum(shift, np.maximum(np.radians(YELLOW_LIMIT) - now, 0)), shift)
    ratio = np.hypot(ca, cb) / np.maximum(np.hypot(ra, rb), 1e-3)
    face = (oval > 0.5) & (known > 0.5)
    usual = max(1.0, float(np.median(ratio[face]))) if np.count_nonzero(face) > 50 else np.inf
    factor = 1 - PATCH_STRENGTH * (1 - np.minimum(1, PATCH_EXCESS * usual / np.maximum(ratio, 1e-3)))
    weight = _smooth(*COVERAGE, near / np.maximum(smooth(person), 1e-3)) * person * oval * warm
    factor = 1 + (factor - 1) * weight
    dim_shift, lifted = _lifted(cur, cam, valid * person, smooth)
    lifted = 1 + (lifted - 1) * person * oval
    turn = smooth(shift) * weight + smooth(dim_shift) * (1 - weight) * person * oval * warm
    return (STRENGTH * turn).astype(np.float32), np.minimum(factor, lifted).astype(np.float32)


def finish_face_hue(master, labels, faces, matte, reference, clothing):
    """Correct faces in place using the clothing stage's JPEG registration."""
    audit = {"policy": POLICY, "face_policy": OVAL_POLICY, "yellow_limit_deg": YELLOW_LIMIT,
             "strength": STRENGTH, "changed_pixels": 0, "faces": []}
    if clothing["status"] == "no_person" or not faces:
        return {**audit, "status": "no_face"}
    if clothing["status"] == "fallback_n3b":
        return {**audit, "status": "no_reference", "reason": clothing["reason"]}
    camera = reference()
    warp = np.asarray(clothing["camera_to_master"], np.float64)
    camera_scale = float(np.sqrt(abs(np.linalg.det(warp[:, :2]))))
    height, width = master.shape[:2]
    for face in faces:
        short = min(float(face["w"]), float(face["h"]))
        region, oval = face_oval(master.shape, face)
        if not oval.size or short / camera_scale < MIN_CAMERA_FACE:
            audit["faces"].append({"status": "too_small"})
            continue
        rows, cols = region
        full = oval.shape[::-1]
        scale = min(1.0, GRID / short)
        size = tuple(max(8, round(n * scale)) for n in full)
        # Pixel centres: grid x = (master x - left + 0.5) * size / full - 0.5.
        sx, sy = size[0] / full[0], size[1] / full[1]
        to_grid = np.array([[sx, 0, (0.5 - cols.start) * sx - 0.5], [0, sy, (0.5 - rows.start) * sy - 0.5]])
        matrix = to_grid[:, :2] @ warp
        matrix[:, 2] += to_grid[:, 2]
        cam = cv2.warpAffine(camera, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = camera_valid(camera.shape, matrix, size)
        cur = cv2.resize(master[region], size, interpolation=cv2.INTER_AREA)
        # Only the person inside the oval counts, not the background next to the cheek.
        coarse = min(scale, PERSON_GRID / max(width, height))
        whole = (max(8, round(width * coarse)), max(8, round(height * coarse)))
        people = face_protection(master.shape, whole, [face], labels, matte)[0]
        back = np.array([[whole[0] / width / sx, 0, 0], [0, whole[1] / height / sy, 0]])
        back[:, 2] = [(cols.start + 0.5 / sx) * whole[0] / width - 0.5,
                      (rows.start + 0.5 / sy) * whole[1] / height - 0.5]
        person = cv2.warpAffine(people, back, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        turn, factor = _field(oklab(cur, 65535).astype(np.float32), oklab(cam, 255).astype(np.float32), valid,
                              person, cv2.resize(oval, size, interpolation=cv2.INTER_AREA), short * scale)
        if max(float(np.abs(turn).max()), float(1 - factor.min())) < 1e-3:
            audit["faces"].append({"status": "unchanged"})
            continue
        turn, factor = (cv2.resize(x, full, interpolation=cv2.INTER_LINEAR) for x in (turn, factor))
        selected = (np.abs(turn) > 1e-4) | (factor < 1 - 1e-4)
        block = master[region]
        original = block[selected]
        lab = oklab(original, 65535)
        cos, sin = np.cos(turn[selected]) * factor[selected], np.sin(turn[selected]) * factor[selected]
        x, y = lab[:, 1].copy(), lab[:, 2].copy()
        lab[:, 1], lab[:, 2] = x * cos - y * sin, x * sin + y * cos
        updated = np.rint(srgb_encode(in_gamut_linear(lab)) * 65535).astype(np.uint16)
        block[selected] = updated
        audit["changed_pixels"] += int(np.count_nonzero(np.any(updated != original, axis=1)))
        core = oval >= 1
        audit["faces"].append({"status": "applied",
                               "mean_rotation_deg": round(float(np.degrees(turn[core].mean())), 2),
                               "lowest_chroma_factor": round(float(factor.min()), 3)})
    return {**audit, "status": "applied" if audit["changed_pixels"] else "unchanged"}
