"""OneFormer ADE20K geometry for the experimental N3 look."""

import cv2
import numpy as np

SKY = 2
TREE = 4
PERSON = 12
SKY_STRENGTH = 0.25
VIBRANCE_REDUCTION = 0.60
CLOTHING_GAP = 0.03  # of the long side


def accepted_sky(labels):
    """Drop tiny components and ambiguous upper corners on dominant facades."""
    mh, mw = labels.shape
    sky = (labels == SKY).astype(np.uint8)
    detected_sky = float(np.mean(sky))
    _, regions, stats, _ = cv2.connectedComponentsWithStats(sky, connectivity=8)
    valid = stats[:, cv2.CC_STAT_AREA] >= max(16, sky.size * 0.001)
    valid[0] = False
    facade = (labels == 0) | (labels == 1)
    rejected = 0
    if np.mean(facade) > 0.50:
        # A narrow upper corner on a dominant facade is ambiguous (e.g. glass
        # reflecting clouds). Err on the side of no sky enhancement there.
        for i, (x, y, rw, rh, _) in enumerate(stats):
            if valid[i] and y == 0 and (x == 0 or x + rw == mw) and rw <= 0.24 * mw and rh <= 0.45 * mh:
                valid[i] = False
                rejected += 1
    sky = valid[regions].astype(np.uint8)
    return sky, {"raw_sky_fraction": detected_sky, "ambiguous_facade_sky_components": rejected,
                 "sky_components": int(np.count_nonzero(valid)), "sky_fraction": float(np.mean(sky))}


def subject_mask(labels, matte):
    subject = labels == PERSON
    if matte is not None:
        mh, mw = labels.shape
        subject |= cv2.resize(np.asarray(matte, np.float32), (mw, mh), interpolation=cv2.INTER_AREA) >= 0.42
    return subject


def clothing_mask(subject):
    """The subject with the gaps between and inside people closed.

    Labels and matte sometimes both miss a patch of a dress. It then got the vibrance meant
    for the background, and a pale blue shade turned into a vivid blue spot. Muted colours
    in a real gap between people only miss that extra vibrance.
    """
    reach = max(1, round(CLOTHING_GAP * max(subject.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    return cv2.morphologyEx(subject.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def scene_masks(labels, shape, matte):
    """Feather sky inwards and taper local contrast around silhouettes."""
    from .look import _smooth

    labels = np.asarray(labels)
    if labels.ndim != 2 or min(labels.shape) < 2 or labels.dtype != np.uint8 or labels.max() >= 150:
        raise ValueError("OneFormer ADE20K uint8 semantic labels required")
    h, w = shape[:2]
    mh, mw = labels.shape
    if abs(w * mh / (h * mw) - 1) > 0.02:
        raise ValueError("OneFormer mask does not match the photograph's geometry")
    sky, sky_audit = accepted_sky(labels)
    subject = subject_mask(labels, matte)
    support = (sky.astype(bool) & ~subject).astype(np.uint8)
    feather = max(2.0, max(labels.shape) * 0.005)
    if np.any(support):
        distance = cv2.distanceTransform(support, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ramp = _smooth(1.0, 1.0 + feather, distance)
    else:
        ramp = np.zeros_like(sky, dtype=np.float32)
    edge = np.zeros_like(sky)
    for mask in (sky, subject.astype(np.uint8), (labels == TREE).astype(np.uint8)):
        edge |= cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if np.any(edge):
        distance = cv2.distanceTransform(1 - edge, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        detail_keep = 0.12 + 0.88 * _smooth(0.0, max(labels.shape) * 0.012, distance)
    else:
        detail_keep = np.ones_like(sky, dtype=np.float32)
    def up(mask):
        return cv2.resize(mask.astype(np.float32, copy=False), (w, h), interpolation=cv2.INTER_LINEAR)

    audit = {
        "labels_shape": [mh, mw],
        **sky_audit,
        "sky_feather_small_px": feather,
        "sky_strength": SKY_STRENGTH,
        "high_chroma_vibrance_reduction": VIBRANCE_REDUCTION,
        "clothes_zero_vibrance_chroma": 0.05,
    }
    return {"sky": up(ramp), "sky_colour": up(sky), "detail": up(detail_keep),
            "facade": up((labels == 0) | (labels == 1)), "grass": up(labels == 9),
            "clothing": up(clothing_mask(subject)), "audit": audit}
