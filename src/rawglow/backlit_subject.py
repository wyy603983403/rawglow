"""Lift dark, backlit people in the finished rich look using MODNet."""

import cv2
import numpy as np

from .clothing_colour import in_gamut_linear, oklab
from .look import STRIP, _smooth, srgb_encode

POLICY = "modnet-backlit-subject-v3"
FACE_LIMIT = 0.55
BACKGROUND_GAP = 0.15
TARGET_FACE = 0.60
MAX_LIFT = 0.10
HIGHLIGHT_FLOOR = 0.76


def is_dark_subject(readings):
    face, gap = readings["face_L"], readings["gap_L"]
    return face is not None and gap is not None and face < FACE_LIMIT and gap >= BACKGROUND_GAP


def _face_core(shape, faces):
    height, width = shape[:2]
    mask = np.zeros((height, width), bool)
    for face in faces:
        x, y, w, h = (face[key] for key in ("x", "y", "w", "h"))
        x0, x1 = max(0, round(x + .22 * w)), min(width, round(x + .78 * w))
        y0, y1 = max(0, round(y + .23 * h)), min(height, round(y + .83 * h))
        mask[y0:y1, x0:x1] = True
    return mask


def _readings(light, face, alpha):
    def mean(mask, minimum):
        return float(light[mask].mean(dtype=np.float64)) if np.count_nonzero(mask) >= minimum else None

    person = mean(alpha >= .85, 200)
    background = mean(alpha <= .05, 200)
    return {"face_L": mean(face, 32), "person_L": person, "background_L": background,
            "gap_L": None if person is None or background is None else background - person}


def _fill_pinholes(alpha, radius):
    """Close tiny holes inside the person in place; return how many.

    MODNet sometimes leaves a pinhole, for instance in a reflection it took for the person.
    The lift fades out toward every matte edge, so one such hole became a round dark spot as
    wide as the fade. Holes at the frame edge or larger than the fade are real background.
    """
    reach = int(np.ceil(radius))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha <= .35).astype(np.uint8), connectivity=8)
    height, width = alpha.shape
    filled = 0
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if area > radius ** 2 or max(w, h) > 2 * radius or min(x, y) == 0 or x + w == width or y + h == height:
            continue
        window = np.s_[max(0, y - 2 * reach):y + h + 2 * reach, max(0, x - 2 * reach):x + w + 2 * reach]
        size = 2 * max(w, h) + 1
        closed = cv2.morphologyEx(alpha[window], cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        near = cv2.distanceTransform((labels[window] != index).astype(np.uint8), cv2.DIST_L2, 5) <= reach / 2
        alpha[window][near] = closed[near]
        filled += 1
    return filled


def _bright_surround(light, alpha, radius):
    """0..1: how clearly the background next to each pixel is brighter than any lifted tone.

    The lift fades out toward the matte edge so that an inexact matte cannot brighten a rim
    of dark background. Against a bright sky the lightness limit already prevents that, and
    the fade only drew a dark line around the person.
    """
    height, width = light.shape
    size = max(1, round(width / 4)), max(1, round(height / 4))
    outside = cv2.resize((alpha <= .05).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    bright = cv2.resize(np.where(alpha <= .05, light, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    sigma = radius / 4
    share = cv2.GaussianBlur(outside, (0, 0), sigma)
    level = cv2.GaussianBlur(bright, (0, 0), sigma) / np.maximum(share, 1e-4)
    level[share < 1e-3] = 0
    return cv2.resize(_smooth(.66, HIGHLIGHT_FLOOR, level).astype(np.float32), (width, height),
                      interpolation=cv2.INTER_LINEAR)


def finish_backlit_subject(master, faces, matte_for_image):
    """Modify eligible pixels in place and return the readings used by A1."""
    audit = {"policy": POLICY, "triggered": False, "changed_pixels": 0, "max_delta_L": 0.,
             "before": dict.fromkeys(("face_L", "person_L", "background_L", "gap_L"))}
    if not faces:
        return {**audit, "status": "no_face"}

    height, width = master.shape[:2]
    face = _face_core(master.shape, faces)
    factor = min(1., 1600 / max(height, width))
    rgb8 = np.rint(master.astype(np.float32) / 257).astype(np.uint8)
    small = cv2.resize(rgb8, (max(32, round(width * factor)), max(32, round(height * factor))),
                       interpolation=cv2.INTER_AREA)
    del rgb8
    alpha, evidence = matte_for_image(small)
    if evidence is not None:
        audit["modnet"] = evidence
    alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
    light = np.empty((height, width), np.float32)
    for top in range(0, height, STRIP):
        light[top:top + STRIP] = oklab(master[top:top + STRIP], 65535)[..., 0]
    audit["before"] = _readings(light, face, alpha)
    audit["triggered"] = is_dark_subject(audit["before"])
    if not audit["triggered"]:
        return {**audit, "status": "not_backlit"}

    radius = max(8., 12 * max(height, width) / 1800)
    matte = alpha.copy()
    audit["filled_pinholes"] = _fill_pinholes(matte, radius)
    distance = cv2.distanceTransform((matte > .35).astype(np.uint8), cv2.DIST_L2, 5)
    weight = _smooth(.35, .90, matte) * np.maximum(_smooth(0., radius, distance),
                                                   _bright_surround(light, matte, radius))
    del distance, matte
    weight *= _smooth(.03, .16, light) * (1 - _smooth(.53, HIGHLIGHT_FLOOR, light))
    deficit = TARGET_FACE - audit["before"]["face_L"]
    # Leave room for the OKLab lightness error from 16-bit RGB rounding.
    amount = min(MAX_LIFT - .00002, deficit / max(.001, float(weight[face].mean())))
    for top in range(0, height, STRIP):
        block = master[top:top + STRIP]
        old_light = light[top:top + STRIP]
        delta = np.minimum(weight[top:top + STRIP] * amount, np.maximum(HIGHLIGHT_FLOOR - old_light, 0))
        selected = delta > 0
        if not selected.any():
            continue
        old = block[selected]
        new_lab = oklab(old, 65535)
        new_lab[:, 0] += delta[selected]
        new = np.rint(srgb_encode(in_gamut_linear(new_lab)) * 65535).astype(np.uint16)
        audit["changed_pixels"] += int(np.count_nonzero(np.any(new != old, axis=1)))
        new_light = oklab(new, 65535)[:, 0]
        audit["max_delta_L"] = max(audit["max_delta_L"], float((new_light - old_light[selected]).max()))
        old_light[selected] = new_light
        block[selected] = new
    return {**audit, "status": "applied", "after": _readings(light, face, alpha)}
