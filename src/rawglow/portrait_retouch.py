"""P1c low-frequency skin correction in native OKLab coordinates."""

import time

import cv2
import numpy as np

from . import look
from .portrait_models import PortraitModels

STRENGTH = {"natural": 0.30, "strong": 0.60}
# SegFace can label hair over skin (a lit white beard) as skin. Retouching it
# flattens the strands into a smooth patch, so pixels much less saturated than
# this face's own skin (OKLab C/L against its 75th percentile) are left alone.
HAIR_SATURATION = (0.35, 0.6)


def skin_saturation_gate(lab, mask):
    """1 on pixels as saturated as the face's skin, 0 on near-neutral hair."""
    saturation = np.hypot(lab[..., 1], lab[..., 2]) / np.maximum(lab[..., 0], 0.05)
    saturation = cv2.GaussianBlur(saturation.astype(np.float32), (0, 0), 1.5)
    if np.count_nonzero(mask) < 64:
        return np.ones_like(saturation)
    reference = float(np.quantile(saturation[mask], 0.75))
    if reference <= 1e-4:
        return np.ones_like(saturation)
    return look._smooth(*HAIR_SATURATION, saturation / np.float32(reference)).astype(np.float32)


def spot_offsets(lab, weight, short_side):
    """Limit repair to isolated red chroma outliers with clean skin around them."""
    delta = np.zeros_like(lab[..., 1:])
    if short_side < 120:
        return delta, 0
    radius = max(3, min(10, round(short_side * 0.014)))
    a = lab[..., 1]
    background = cv2.GaussianBlur(a, (0, 0), radius * 1.5)
    signal = cv2.GaussianBlur(a, (0, 0), 1.4) - background
    seed = ((signal > 0.014) & (weight > 0.65)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    repaired = 0
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if not (
            8 <= area <= 3.15 * radius**2 and max(w, h) <= radius * 3 and max(w, h) <= 3 * min(w, h)
        ):
            continue
        pad = radius * 2
        roi = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        mark = (labels[roi] == i).astype(np.uint8)
        distance = cv2.distanceTransform(1 - mark, cv2.DIST_L2, 5)
        ring = (distance >= radius * 0.7) & (distance <= radius * 1.7)
        clean = ring & (weight[roi] > 0.65) & (labels[roi] == 0)
        if clean.sum() < 0.85 * ring.sum() or clean.sum() < 16:
            continue
        local = lab[roi]
        target = np.median(local[clean], axis=0)
        centre = np.median(local[mark.astype(bool)], axis=0)
        diff = centre - target
        ring_spread = np.percentile(local[clean], [10, 90], axis=0)
        if (
            np.any((ring_spread[1] - ring_spread[0]) > [0.035, 0.015, 0.015])
            or np.any(ring & (labels[roi] != 0))
            or diff[0] < -0.06
            or diff[1] < 0.024
            or abs(diff[2]) > 0.45 * diff[1]
        ):
            continue
        chosen = (
            (distance <= radius * 0.55) & (local[..., 1] > target[1] + 0.004) & (weight[roi] > 0.65)
        )
        delta[roi][chosen] = target[1:] - local[chosen, 1:]
        repaired += 1
    return delta, repaired


def mapped(grid, roi, offset):
    x0, y0, x1, y1 = roi
    dx, dy, side = offset
    scaled = cv2.resize(grid.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
    return scaled[dy : dy + y1 - y0, dx : dx + x1 - x0]


def render(rgb, faces, style, models):
    strength = STRENGTH[style]
    support = np.zeros(rgb.shape[:2], np.float32)
    owner = np.full(rgb.shape[:2], -1, np.int32)
    parts = []
    for index, face in enumerate(faces):
        roi, offset, skin, hard, child = models.analyse(rgb, face)
        x0, y0, x1, y1 = roi
        fx, fy, fw, fh = [float(face[k]) for k in ("x", "y", "w", "h")]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = ((xx - fx - fw / 2) / (0.55 * fw)) ** 2 + (
            (yy - fy - fh / 2) / (0.68 * fh)
        ) ** 2 < 1
        mask = (mapped(hard, roi, offset) > 0.5) & inside
        region = np.s_[y0:y1, x0:x1]
        lab = look._to_lab(look.srgb_decode(rgb[region].astype(np.float32) / 65535))
        gate = skin_saturation_gate(lab, mask)
        mask &= gate > 0.5
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        blend = np.clip(distance / max(5.0, fw * 0.055), 0, 1) * mapped(skin, roi, offset) * gate
        if min(fw, fh) >= 48 and np.count_nonzero(blend > 0.5) >= 64:
            choose = blend > support[region]
            support[region][choose] = blend[choose]
            owner[region][choose] = index
        parts.append((region, child, min(fw, fh)))
    out = rgb.copy()
    records = []
    for index, (region, child, short_side) in enumerate(parts):
        selected = owner[region] == index
        amount = strength * (0.5 if child else 1.0)
        record = {
            "face_index": index,
            "effective_strength": amount,
            "skin_pixels": int(selected.sum()),
        }
        records.append(record)
        if not selected.any():
            record["reason"] = "insufficient reliable skin or fully overlapped"
            continue
        weight = support[region] * selected
        lab = look._to_lab(look.srgb_decode(rgb[region].astype(np.float32) / 65535))
        low = cv2.GaussianBlur(lab[..., 0], (0, 0), 2.2)
        centre = np.average(low[selected], weights=weight[selected])
        delta, record["red_spots"] = spot_offsets(lab, weight, short_side)
        delta -= weight[..., None] * (
            delta[selected].sum(axis=0, dtype=np.float64) / weight.sum(dtype=np.float64)
        )
        lab[..., 1:] += delta
        lab[..., 0] += amount * weight * (centre - low)
        out[region][selected] = np.rint(
            look.srgb_encode(look._to_linear(lab[selected])) * 65535
        ).astype(np.uint16)
    return out, records


class Retoucher:
    def __init__(self, root, style, device):
        self.root, self.style, self.device = root, style, device
        self.models = None

    def __call__(self, rgb, faces):
        start = time.perf_counter()
        if self.models is None:
            try:
                self.models = PortraitModels(self.root, self.device)
            except (OSError, ImportError, RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"Could not load local portrait models on {self.device}: {exc}. See README portrait setup or explicitly select --retouch off."
                ) from exc
        out, records = render(rgb, faces, self.style, self.models)
        return out, {
            "style": self.style,
            "device": self.device,
            "model_devices": self.models.model_devices,
            "faces": records,
            "seconds": time.perf_counter() - start,
            "quality_approved": False,
        }
