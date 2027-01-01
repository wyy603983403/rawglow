"""Limit the finished rich sky against the aligned camera JPEG."""

import cv2
import numpy as np

from .clothing_colour import (
    AlignmentError,
    align_camera,
    camera_valid,
    in_gamut_linear,
    oklab,
    person_support,
)
from .look import STRIP, _smooth, srgb_encode
from .people_colour import face_protection
from .scene_sky import accepted_sky, subject_mask

POLICY = "camera-jpeg-sky-limits-v5"
MAX_DARKER_L = 0.05
MAX_CHROMA_RATIO = 1.30
FEATHER_REFERENCE_EDGE = 1800
SKY_FEATHER = 2.6
SUBJECT_FEATHER = 5.0
SKYLINE_REACH = 6.0
SKY_BLUE = (0.0, 0.02)
SKY_LIGHTNESS = (0.55, 0.70)


def _limit_pixels(current, camera, weights, chroma_weights, skyline):
    lab = oklab(current, 65535)
    ref = oklab(camera, 255)
    # Around the skyline only what still looks like sky is limited: blue here, bright in the camera JPEG.
    looks_like_sky = _smooth(*SKY_BLUE, -lab[:, 2]) * _smooth(*SKY_LIGHTNESS, ref[:, 0])
    chroma_weights = np.maximum(chroma_weights, skyline * looks_like_sky)
    floor = ref[:, 0] - MAX_DARKER_L
    cap = np.hypot(ref[:, 1], ref[:, 2]) * MAX_CHROMA_RATIO
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    changed = ((lab[:, 0] < floor) & (weights > 0)) | ((chroma > cap) & (chroma_weights > 0))
    lab = lab[changed]
    weight, chroma_weight = weights[changed], chroma_weights[changed]
    lab[:, 0] += weight * np.maximum(floor[changed] - lab[:, 0], 0)
    ratio = np.minimum(chroma[changed], cap[changed]) / np.maximum(chroma[changed], 1e-8)
    lab[:, 1:] *= (1 - chroma_weight * (1 - ratio))[:, None]
    return changed, np.rint(srgb_encode(in_gamut_linear(lab)) * 65535).astype(np.uint16)


def finish_sky(master, labels, faces, matte, reference, *, clothing=None):
    """Shrink excessive sky saturation and darkness in place, after either look backend."""
    mask, detection = accepted_sky(labels)
    audit = {"policy": POLICY, "max_darker_L": MAX_DARKER_L, "max_chroma_ratio": MAX_CHROMA_RATIO,
             "sky_feather_at_1800": SKY_FEATHER, "subject_feather_at_1800": SUBJECT_FEATHER,
             "skyline_reach_at_1800": SKYLINE_REACH,
             "changed_pixels": 0, **detection}
    if not mask.any():
        status = "no_accepted_sky" if detection["raw_sky_fraction"] else "no_sky"
        return {**audit, "status": status}

    height, width = master.shape[:2]
    size = (width, height)
    protected = cv2.resize(subject_mask(labels, matte).astype(np.uint8), size,
                           interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    allowed = (cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5) & ~protected
    if not allowed.any():
        return {**audit, "status": "protected_sky"}

    try:
        camera = reference()
        if clothing is not None and clothing["status"] == "applied":
            alignment = {key: clothing[key] for key in ("camera_to_master", "inliers", "matches")}
            warp = np.asarray(alignment["camera_to_master"], dtype=np.float64)
        else:
            warp, alignment = align_camera(camera, master)
    except AlignmentError as exc:
        return {**audit, "status": "no_reference", "reason": str(exc)}

    valid = camera_valid(camera.shape, warp, size)
    allowed &= valid
    if not allowed.any():
        return {**audit, **alignment, "status": "no_aligned_sky"}

    scale = max(1., max(size) / FEATHER_REFERENCE_EDGE)
    distance = cv2.distanceTransform(allowed.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    weights = _smooth(0., SKY_FEATHER * scale, distance)
    del distance
    chroma_weights = weights
    if protected.any():
        # Colour is limited right up to people: fading it out there left a rim of
        # unlimited blue around them. Lightness still fades, because beside a dark
        # outline a slightly misplaced camera JPEG would brighten the outline itself.
        distance = cv2.distanceTransform((allowed | protected).astype(np.uint8), cv2.DIST_L2,
                                         cv2.DIST_MASK_PRECISE)
        chroma_weights = _smooth(0., SKY_FEATHER * scale, distance)
        distance = cv2.distanceTransform((~protected).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        weights = weights * _smooth(0., SUBJECT_FEATHER * scale, distance)
        chroma_weights = chroma_weights * ~protected
        del distance
    # The sky labels are coarse: they miss the real skyline by a few pixels either way, and
    # fading the colour limit out along them left a jagged bright blue line on trees and roofs.
    distance = cv2.distanceTransform((~allowed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Hair tips just outside the labelled person, which only the matte found, were limited neither
    # here nor by the clothing step and turned blue. A person the labels missed entirely stays out.
    labelled = person_support(labels, master.shape)
    beside = ~protected
    if labelled.any():
        gap = cv2.distanceTransform((~labelled).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        beside = np.maximum(beside, 1 - _smooth(.5 * SKYLINE_REACH * scale, 1.5 * SKYLINE_REACH * scale, gap)) * ~labelled
        del gap
    skyline = (1 - _smooth(0., SKYLINE_REACH * scale, distance)) * (valid * beside)
    del distance, protected, valid, labelled, beside
    # People are already excluded; only faces nobody segmented need their box.
    boxes = face_protection(master.shape, mask.shape[::-1], faces, labels, matte)[1]
    if boxes.any():
        outside = 1 - cv2.resize(boxes, size, interpolation=cv2.INTER_LINEAR)
        weights, chroma_weights, skyline = weights * outside, chroma_weights * outside, skyline * outside

    eligible = int(np.count_nonzero(allowed))
    changed_pixels = 0
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        rows, cols = np.nonzero(skyline[top:bottom])
        if len(rows) == 0:
            continue
        matrix = warp.copy()
        matrix[1, 2] -= top
        aligned = cv2.warpAffine(camera, matrix, (width, bottom - top), borderMode=cv2.BORDER_REPLICATE)
        block = master[top:bottom]
        original = block[rows, cols]
        changed, updated = _limit_pixels(original, aligned[rows, cols],
                                         weights[top:bottom][rows, cols],
                                         chroma_weights[top:bottom][rows, cols],
                                         skyline[top:bottom][rows, cols])
        block[rows[changed], cols[changed]] = updated
        changed_pixels += int(np.count_nonzero(np.any(original[changed] != updated, axis=1)))
    return {**audit, **alignment, "status": "applied", "eligible_pixels": eligible,
            "changed_pixels": changed_pixels}
