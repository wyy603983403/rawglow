"""Bring body skin toward the aligned camera hue without changing protected faces."""

import cv2
import numpy as np

from .clothing_colour import camera_rgb_strip, oklab, person_support
from .look import STRIP, _to_linear, srgb_encode
from .people_colour import OVAL_POLICY, camera_skin_pixels, face_oval

POLICY = 'camera-jpeg-body-skin-hue-v1'
ROTATION = .73
FEATHER_EXPONENT = .10


def _correct_pixels(current, reference_ab, weight):
    lab = oklab(current, 65535)
    a, b = lab[:, 1], lab[:, 2]
    old_chroma = np.hypot(a, b)
    hue = np.arctan2(b, a)
    target_hue = np.arctan2(reference_ab[:, 1], reference_ab[:, 0])
    shift = (target_hue - hue + np.pi) % (2 * np.pi) - np.pi
    hue += shift * ROTATION * weight * np.clip((old_chroma - .012) / .012, 0, 1)
    cap = np.hypot(reference_ab[:, 0], reference_ab[:, 1]) * 1.10
    chroma = old_chroma - np.maximum(old_chroma - cap, 0) * weight * .70
    lab[:, 1] = chroma * np.cos(hue)
    lab[:, 2] = chroma * np.sin(hue)
    return np.rint(srgb_encode(_to_linear(lab)) * 65535).astype(np.uint16)


def finish_body_skin(master, labels, faces, reference, clothing):
    """Update eligible skin in place using the clothing stage's JPEG registration."""
    audit = {'policy': POLICY, 'face_policy': OVAL_POLICY, 'hue_rotation': ROTATION, 'feather_exponent': FEATHER_EXPONENT,
             'changed_pixels': 0, 'eligible_pixels': 0}
    if clothing['status'] == 'no_person':
        return {**audit, 'status': 'no_person'}
    if clothing['status'] == 'fallback_n3b':
        return {**audit, 'status': 'no_reference', 'reason': clothing['reason']}

    camera = reference()
    warp = np.asarray(clothing['camera_to_master'], dtype=np.float64)
    height, width = master.shape[:2]
    support = person_support(labels, master.shape)
    ovals = [face_oval(master.shape, face) for face in faces]
    for region, oval in ovals:
        support[region] &= oval < 1
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        if support[top:bottom].any():
            rgb, valid = camera_rgb_strip(camera, warp, width, top, bottom)
            support[top:bottom] &= valid & camera_skin_pixels(oklab(rgb, 255))
    audit['eligible_pixels'] = int(np.count_nonzero(support))
    if not audit['eligible_pixels']:
        return {**audit, 'status': 'no_skin'}
    weights = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 5)
    weights /= np.float32(8)
    np.minimum(weights, 1, out=weights)
    np.power(weights, FEATHER_EXPONENT, out=weights)
    for region, oval in ovals:
        weights[region] *= 1 - oval
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        selected = support[top:bottom]
        if selected.any():
            rgb, _ = camera_rgb_strip(camera, warp, width, top, bottom)
            block = master[top:bottom]
            original = block[selected]
            updated = _correct_pixels(original, oklab(rgb[selected], 255)[:, 1:],
                                      weights[top:bottom][selected])
            block[selected] = updated
            audit['changed_pixels'] += int(np.count_nonzero(np.any(updated != original, axis=1)))
    return {**audit, 'status': 'applied'}
