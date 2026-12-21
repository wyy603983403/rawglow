"""Extend camera-referenced clothing limits to connected sheer fabric."""

import cv2
import numpy as np

from .chroma_cap import colour_cap
from .clothing_colour import (
    CAMERA_CUTOFF,
    MAX_RATIO,
    VIVID_MAX_RATIO,
    _resize_matrix,
    camera_rgb_strip,
    oklab,
)
from .look import STRIP, _smooth
from .people_colour import camera_skin_pixels, face_region

POLICY = "modnet-connected-sheer-clothing-v1"
FABRIC_LIKE = (81, 92, 131)
RAIL = 38
PERSON = 12


def _face_mask(shape, faces):
    protected = np.zeros(shape[:2], bool)
    for face in faces:
        protected[face_region(shape, face)] = True
    return protected


def _joined_fabric(master, labels, faces, alpha, camera, warp):
    """Find soft person fabric attached to a chromatically continuous clothing seed."""
    h, w = master.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    shape = (round(h * scale), round(w * scale))
    size = shape[::-1]
    xform = (_resize_matrix((w, h), size) @ np.vstack((warp, [0, 0, 1])))[:2]
    ref, valid = camera_rgb_strip(camera, xform, size[0], 0, size[1])
    lab = oklab(ref, 255)
    c = np.hypot(lab[..., 1], lab[..., 2])
    skin = camera_skin_pixels(lab)
    sem = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    face = (
        cv2.resize(
            _face_mask(master.shape, faces).astype(np.uint8), size, interpolation=cv2.INTER_AREA
        )
        > 0.05
    )
    matte = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    good = valid & ~face & ~skin & (matte >= 0.5) & (c >= 0.018)
    seed = (sem == PERSON) & good
    fabric = np.isin(sem, FABRIC_LIKE)
    extension = good & ((sem == RAIL) | fabric)
    if not seed.any() or not (extension & fabric).any():
        return np.zeros((h, w), bool)
    distance, nearest = cv2.distanceTransformWithLabels(
        (~seed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest_ab = np.zeros((int(nearest.max()) + 1, 2), np.float32)
    nearest_ab[nearest[seed]] = lab[seed, 1:]
    guide = nearest_ab[nearest]
    guide_c = np.hypot(guide[..., 0], guide[..., 1])
    similarity = (guide * lab[..., 1:]).sum(axis=2)
    near_colour = (similarity >= 0.75 * c * guide_c) & (c <= guide_c * 2.6) & (c >= guide_c * 0.40)
    extension &= (distance <= 0.135 * max(size)) & near_colour
    n, parts = cv2.connectedComponents((extension | seed).astype(np.uint8), connectivity=8)
    linked = np.bincount(parts[seed].ravel(), minlength=n) > 0
    cloth_counts = np.bincount(parts[extension & fabric].ravel(), minlength=n)
    kept = extension & linked[parts] & (cloth_counts[parts] >= max(60, 0.00015 * np.prod(size)))
    return cv2.resize(kept.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def finish_sheer_clothing(master, labels, faces, matte, reference, clothing):
    """Extend an existing, registered clothing correction to connected soft fabric."""
    audit = {
        "policy": POLICY,
        "expanded_pixels": 0,
        "changed_pixels": 0,
        "before_ratio": None,
        "after_ratio": None,
        "by_semantic_label": {},
    }
    if matte is None or not (labels == PERSON).any() or not (matte >= 0.5).any():
        return {**audit, "status": "no_person"}
    if clothing["status"] != "applied":
        return {
            **audit,
            "status": "no_reference",
            "reason": clothing.get("reason", clothing["status"]),
        }
    camera = reference()
    warp = np.asarray(clothing["camera_to_master"], dtype=np.float64)
    alpha = cv2.resize(matte, master.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    h, w = master.shape[:2]
    coarse = _joined_fabric(master, labels, faces, alpha, camera, warp)
    sem = cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    background = (alpha < 0.5) | ~np.isin(sem, [*FABRIC_LIKE, RAIL])
    protected = background | _face_mask(master.shape, faces)
    allowed = coarse & ~protected
    if not allowed.any():
        return {**audit, "status": "no_connected_fabric"}
    for top in range(0, h, STRIP):
        bottom = min(top + STRIP, h)
        if allowed[top:bottom].any():
            ref, valid = camera_rgb_strip(camera, warp, w, top, bottom)
            pick = allowed[top:bottom]
            occurs = np.nonzero(pick)
            cameras = oklab(ref[occurs], 255)
            pick[occurs] = valid[occurs] & ~camera_skin_pixels(cameras)
    distance = cv2.distanceTransform(allowed.astype(np.uint8), cv2.DIST_L2, 5)
    weight = _smooth(0.0, max(w, h) / 1800 * 3.5, distance)
    changed = np.zeros((h, w), dtype=bool)
    cam_sum = old_sum = new_sum = 0.0
    for top in range(0, h, STRIP):
        bottom = min(top + STRIP, h)
        pick = allowed[top:bottom]
        if not pick.any():
            continue
        ref, _ = camera_rgb_strip(camera, warp, w, top, bottom)
        cams = ref[pick]
        cl = oklab(cams, 255)
        c = np.hypot(cl[:, 1], cl[:, 2])
        cap = np.where(c >= CAMERA_CUTOFF, VIVID_MAX_RATIO, MAX_RATIO)
        current = master[top:bottom][pick]
        adjusted, c0, c1, c2, _, _, _ = colour_cap(current, cams, cap, weight[top:bottom][pick])
        master[top:bottom][pick] = adjusted
        changed[top:bottom][pick] = np.any(adjusted != current, axis=1)
        cam_sum += float(c0.sum(dtype=np.float64))
        old_sum += float(c1.sum(dtype=np.float64))
        new_sum += float(c2.sum(dtype=np.float64))

    ids, n = np.unique(sem[changed], return_counts=True)
    audit.update(
        expanded_pixels=int(allowed.sum()),
        changed_pixels=int(changed.sum()),
        before_ratio=old_sum / cam_sum if cam_sum > 0 else None,
        after_ratio=new_sum / cam_sum if cam_sum > 0 else None,
        by_semantic_label={str(k): int(v) for k, v in zip(ids, n)},
    )
    return {**audit, "status": "applied"}
