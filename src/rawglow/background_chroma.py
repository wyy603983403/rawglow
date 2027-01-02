"""Protect people and sky while capping the chroma of the rest of the photograph."""

import cv2
import numpy as np

from .chroma_cap import colour_cap
from .clothing_colour import AlignmentError, _resize_matrix, align_camera, camera_rgb_strip, oklab
from .look import STRIP, _smooth
from .people_colour import SOLID_ALPHA, face_protection
from .scene_sky import accepted_sky

POLICY = "camera-jpeg-background-chroma-v7"
MAX_RATIO = 1.5
# A camera JPEG much darker than the result is a low ceiling: the same colour
# has less chroma when it is darker (OKLab chroma scales with lightness). Where
# the result is locally lighter than the camera JPEG by more than the deadband,
# the limit rises in proportion. Below the deadband nothing changes.
RELIEF_POLICY = "lightness-relief-v1"
RELIEF_DEADBAND = 1.2
RELIEF_MAX = 2.0
RELIEF_EDGE = 640  # long edge of the grid the two lightnesses are compared on
RELIEF_BLUR = 0.025  # of that edge: the comparison is of areas, not of texture
RELIEF_FLOOR = 0.05  # camera lightness below this is not trusted as a divisor
PLANT = (4, 9, 17, 29, 66, 72)
WATER = (21, 26, 60, 113, 128)
GROUND = (3, 6, 11, 13, 46, 52, 91, 94, 140)
# ADE20K wall, building, ceiling, door, house, column: painted surfaces the
# rich look otherwise pushes well past the camera (pink walls at 1.65-1.72x).
STRUCTURE = (0, 1, 5, 14, 25, 42)
PERSON = 12
SKY = 2
BUILDING = 1
# Everything else in the background. OneFormer often splits one painted object
# between a listed class and another; a limit on only one part draws the split.
OTHER = tuple(sorted(set(range(150)) - {PERSON, SKY} - set(PLANT + WATER + GROUND + STRUCTURE)))
REGIONS = {"plant": PLANT, "water": WATER, "ground": GROUND, "structure": STRUCTURE, "other": OTHER,
           "person_edge": (PERSON,)}
# Person labels this close (fraction of the long edge) to the solid matte are
# trimmed to its outline; farther ones are people MODNet missed and stay whole.
MATTE_REACH = 0.02


def _shared_alignment(camera, master, sky, clothing):
    for step in (sky, clothing):
        if "camera_to_master" in step:
            alignment = {key: step[key] for key in ("camera_to_master", "inliers", "matches")}
            return np.asarray(alignment["camera_to_master"], dtype=np.float64), alignment
    if sky["status"] == "no_reference" or clothing["status"] == "fallback_n3b":
        raise AlignmentError(sky.get("reason", clothing.get("reason", "camera alignment failed")))
    return align_camera(camera, master)


def _lightness_relief(master, camera, warp):
    """Factor >= 1 for the chroma limit on a full-resolution grid, or None if it is 1 everywhere."""
    h, w = master.shape[:2]
    scale = min(1.0, RELIEF_EDGE / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    small = cv2.resize(master, size, interpolation=cv2.INTER_AREA)
    xform = (_resize_matrix((w, h), size) @ np.vstack((warp, [0, 0, 1])))[:2]
    ref, _ = camera_rgb_strip(camera, xform, size[0], 0, size[1])
    sigma = max(1.0, RELIEF_BLUR * max(size))
    ours = cv2.GaussianBlur(oklab(small, 65535)[..., 0], (0, 0), sigma)
    theirs = cv2.GaussianBlur(oklab(ref, 255)[..., 0], (0, 0), sigma)
    relief = np.clip(ours / np.maximum(theirs, RELIEF_FLOOR) / RELIEF_DEADBAND, 1, RELIEF_MAX).astype(np.float32)
    if not (relief > 1).any():
        return None
    return cv2.resize(relief, (w, h), interpolation=cv2.INTER_LINEAR)


def _background_weight(size, labels, matte):
    """1 on background, 0 on sky and people, on a full-resolution (w, h) grid.

    OneFormer's person labels run past the real outline. Stopping the limit there
    left a rim of uncorrected background around people, so the matte decides
    wherever it found the person. The matte alone proves nothing: MODNet also
    marks statues and furniture, often only partly, and sparing those patches
    draws their edge. It counts only where the labels show a person too.
    """
    feather = max(2.0, max(size) / 1800 * 3.0)

    def away_from(mask):
        full = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        if not full.any():
            return np.ones(full.shape, np.float32)
        return _smooth(0.0, feather, cv2.distanceTransform(1 - full, cv2.DIST_L2, 5)).astype(np.float32)

    person, sky = labels == PERSON, accepted_sky(labels)[0] > 0
    if matte is None:
        return away_from(person | sky)
    alpha = cv2.resize(np.asarray(matte, np.float32), labels.shape[::-1], interpolation=cv2.INTER_AREA)
    radius = max(1, round(MATTE_REACH * max(labels.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    found = person & (alpha >= SOLID_ALPHA[1])
    reached = cv2.dilate(found.astype(np.uint8), kernel).astype(bool)
    solid = _smooth(*SOLID_ALPHA, cv2.resize(np.asarray(matte, np.float32), size, interpolation=cv2.INTER_LINEAR))
    solid *= 1 - away_from(person & reached)
    return away_from(sky | (person & ~reached)) * (1 - solid)


def _with_rejected_sky(labels):
    """Labels with sky that the sky steps did not accept turned into part of a building.

    That is mostly a window reflecting the sky. The sky limit leaves it alone, so without
    this nothing limited its blue, and it ended in a hard edge where the label did.
    """
    return np.where((labels == SKY) & (accepted_sky(labels)[0] == 0), np.uint8(BUILDING), labels)


def finish_background_chroma(master, labels, faces, matte, reference, *, sky, clothing):
    """Limit camera-referenced chroma after the shared CPU or CUDA look."""
    audit = {"policy": POLICY, "max_camera_ratio": MAX_RATIO, "changed_pixels": 0, "regions": {},
             "lightness_relief": {"policy": RELIEF_POLICY, "deadband": RELIEF_DEADBAND, "max": RELIEF_MAX,
                                  "relieved_pixels": 0, "max_factor": 1.0}}
    regions = _with_rejected_sky(labels)
    if np.isin(regions, (PERSON, SKY)).all():
        return {**audit, "status": "no_regions"}
    try:
        camera = reference()
        warp, alignment = _shared_alignment(camera, master, sky, clothing)
    except AlignmentError as error:
        return {**audit, "status": "no_reference", "reason": str(error)}
    h, w = master.shape[:2]
    sem = cv2.resize(regions, (w, h), interpolation=cv2.INTER_NEAREST)
    # One feather for the whole background: classes that touch share the limit, so
    # it fades out only toward people and sky.
    weight = _background_weight((w, h), labels, matte)
    # A detected face is evidence of a person too, even where the labels show none.
    boxes = np.maximum(*face_protection(master.shape, labels.shape[::-1], faces, labels, matte))
    if boxes.any():
        weight *= 1 - cv2.resize(boxes, (w, h), interpolation=cv2.INTER_LINEAR)
    relief = _lightness_relief(master, camera, warp)
    relieved, max_factor = 0, 1.0
    audits = {}
    for region, classes in REGIONS.items():
        allowed = np.isin(sem, classes) & (weight > 0)
        counts = {
            "pixels": 0,
            "changed_pixels": 0,
            "feather_pixels": 0,
            "core_over_limit": 0,
            "quantization_repaired_pixels": 0,
        }
        cam_sum = old_sum = new_sum = max_l = max_hue = 0.0
        if allowed.any():
            for top in range(0, h, STRIP):
                bottom = min(top + STRIP, h)
                if not allowed[top:bottom].any():
                    continue
                ref, valid = camera_rgb_strip(camera, warp, w, top, bottom)
                pick = allowed[top:bottom] & valid
                coords = np.nonzero(pick)
                values = master[top:bottom][coords]
                weights = weight[top:bottom][coords]
                cap = MAX_RATIO
                if relief is not None:
                    factor = relief[top:bottom][coords]
                    relieved += int((factor > 1).sum())
                    max_factor = max(max_factor, float(factor.max(initial=1.0)))
                    cap = MAX_RATIO * factor
                adjusted, c0, c1, c2, dl, dh, repairs = colour_cap(values, ref[coords], cap, weights)
                master[top:bottom][coords] = adjusted
                counts["pixels"] += len(values)
                counts["feather_pixels"] += int((weights < 0.9999).sum())
                counts["changed_pixels"] += int(np.any(adjusted != values, axis=1).sum())
                counts["core_over_limit"] += int(
                    ((c2 > c0 * cap + 1e-6) & (weights == 1)).sum()
                )
                counts["quantization_repaired_pixels"] += repairs
                cam_sum += float(c0.sum(dtype=np.float64))
                old_sum += float(c1.sum(dtype=np.float64))
                new_sum += float(c2.sum(dtype=np.float64))
                max_l = max(max_l, dl)
                max_hue = max(max_hue, dh)
        audits[region] = {
            **counts,
            "camera_mean_C": cam_sum / counts["pixels"] if counts["pixels"] else None,
            "before_ratio": old_sum / cam_sum if cam_sum > 1e-8 else None,
            "after_ratio": new_sum / cam_sum if cam_sum > 1e-8 else None,
            "max_changed_delta_L": max_l,
            "max_changed_hue_deg_for_C_gt_0_005": max_hue,
        }
    if any(row["core_over_limit"] for row in audits.values()):
        raise RuntimeError("Background chroma limit exceeded after encoding")
    audit["lightness_relief"].update(relieved_pixels=relieved, max_factor=round(max_factor, 4))
    return {
        **audit,
        **alignment,
        "status": "applied",
        "regions": audits,
        "changed_pixels": sum(row["changed_pixels"] for row in audits.values()),
    }
