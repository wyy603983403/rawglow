"""Protect people and sky while capping the chroma of selected background material."""

import cv2
import numpy as np

from .chroma_cap import colour_cap
from .clothing_colour import AlignmentError, align_camera, camera_rgb_strip
from .look import STRIP, _smooth
from .people_colour import face_region

POLICY = "camera-jpeg-background-chroma-v2"
MAX_RATIO = 1.5
PLANT = (4, 9, 17, 29, 66, 72)
WATER = (21, 26, 60, 113, 128)
GROUND = (3, 6, 11, 13, 46, 52, 91, 94, 140)
# ADE20K wall, building, ceiling, door, house, column: painted surfaces the
# rich look otherwise pushes well past the camera (pink walls at 1.65-1.72x).
STRUCTURE = (0, 1, 5, 14, 25, 42)
REGIONS = {"plant": PLANT, "water": WATER, "ground": GROUND, "structure": STRUCTURE}
TARGET_LABELS = PLANT + WATER + GROUND + STRUCTURE
PERSON = 12
SKY = 2


def _shared_alignment(camera, master, sky, clothing):
    for step in (sky, clothing):
        if "camera_to_master" in step:
            alignment = {key: step[key] for key in ("camera_to_master", "inliers", "matches")}
            return np.asarray(alignment["camera_to_master"], dtype=np.float64), alignment
    if sky["status"] == "no_reference" or clothing["status"] == "fallback_n3b":
        raise AlignmentError(sky.get("reason", clothing.get("reason", "camera alignment failed")))
    return align_camera(camera, master)


def _face_mask(shape, faces):
    protected = np.zeros(shape[:2], bool)
    for face in faces:
        protected[face_region(shape, face)] = True
    return protected


def finish_background_chroma(master, labels, faces, matte, reference, *, sky, clothing):
    """Limit camera-referenced chroma after the shared CPU or CUDA look."""
    audit = {"policy": POLICY, "max_camera_ratio": MAX_RATIO, "changed_pixels": 0, "regions": {}}
    if not np.isin(labels, TARGET_LABELS).any():
        return {**audit, "status": "no_regions"}
    try:
        camera = reference()
        warp, alignment = _shared_alignment(camera, master, sky, clothing)
    except AlignmentError as error:
        return {**audit, "status": "no_reference", "reason": str(error)}
    h, w = master.shape[:2]
    sem = cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    protected = (sem == PERSON) | (sem == SKY) | _face_mask(master.shape, faces)
    if matte is not None:
        protected |= cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.05
    audits = {}
    for region, classes in REGIONS.items():
        allowed = np.isin(sem, classes) & ~protected
        counts = {
            "pixels": 0,
            "changed_pixels": 0,
            "feather_pixels": 0,
            "core_over_limit": 0,
            "quantization_repaired_pixels": 0,
        }
        cam_sum = old_sum = new_sum = max_l = max_hue = 0.0
        if allowed.any():
            distance = cv2.distanceTransform(allowed.astype(np.uint8), cv2.DIST_L2, 5)
            weight = _smooth(0.0, max(2.0, max(w, h) / 1800 * 3.0), distance)
            for top in range(0, h, STRIP):
                bottom = min(top + STRIP, h)
                if not allowed[top:bottom].any():
                    continue
                ref, valid = camera_rgb_strip(camera, warp, w, top, bottom)
                pick = allowed[top:bottom] & valid
                coords = np.nonzero(pick)
                values = master[top:bottom][coords]
                weights = weight[top:bottom][coords]
                adjusted, c0, c1, c2, dl, dh, repairs = colour_cap(
                    values, ref[coords], MAX_RATIO, weights
                )
                master[top:bottom][coords] = adjusted
                counts["pixels"] += len(values)
                counts["feather_pixels"] += int((weights < 0.9999).sum())
                counts["changed_pixels"] += int(np.any(adjusted != values, axis=1).sum())
                counts["core_over_limit"] += int(
                    ((c2 > c0 * MAX_RATIO + 1e-6) & (weights == 1)).sum()
                )
                counts["quantization_repaired_pixels"] += repairs
                cam_sum += float(c0.sum(dtype=np.float64))
                old_sum += float(c1.sum(dtype=np.float64))
                new_sum += float(c2.sum(dtype=np.float64))
                max_l = max(max_l, dl)
                max_hue = max(max_hue, dh)
            del distance, weight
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
    return {
        **audit,
        **alignment,
        "status": "applied",
        "regions": audits,
        "changed_pixels": sum(row["changed_pixels"] for row in audits.values()),
    }
