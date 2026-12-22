"""Portrait retouching stays on skin, not on hair that SegFace calls skin."""
import numpy as np

from rawglow import look
from rawglow import portrait_retouch as retouch


class _AllSkin:
    """SegFace stand-in that labels the whole face box as reliable skin."""

    def analyse(self, rgb, face):
        h, w = rgb.shape[:2]
        side = max(h, w)
        ones = np.ones((side, side), np.float32)
        return (0, 0, w, h), (0, 0, side), ones, ones, False


def _encode(linear):
    return np.rint(look.srgb_encode(np.clip(linear, 0, 1)) * 65535).astype(np.uint16)


def test_white_beard_labelled_as_skin_keeps_its_strands():
    rng = np.random.default_rng(5)
    h, w = 240, 320
    skin = np.float32([0.42, 0.25, 0.18]) * (1 + 0.25 * rng.standard_normal((h, w, 1)).astype(np.float32))
    strands = np.where((np.arange(w) // 3) % 2, 0.85, 0.45).astype(np.float32)[None, :, None]
    beard = np.float32([0.80, 0.78, 0.76]) * strands * np.ones((h, w, 1), np.float32)
    linear = np.where(np.arange(w)[None, :, None] < w // 2, skin, beard)
    rgb = _encode(linear)
    face = {"x": 0, "y": 0, "w": w, "h": h}
    out, records = retouch.render(rgb, [face], "natural", _AllSkin())
    assert records[0]["skin_pixels"] > 0
    changed = np.any(out != rgb, axis=2)
    assert changed[:, 40 : w // 2 - 40].mean() > 0.5
    assert not changed[:, w // 2 + 40 :].any()


def test_pale_low_chroma_face_is_still_retouched():
    rng = np.random.default_rng(6)
    h, w = 200, 200
    pale = np.float32([0.80, 0.70, 0.64]) * (1 + 0.2 * rng.standard_normal((h, w, 1)).astype(np.float32))
    rgb = _encode(pale)
    out, _ = retouch.render(rgb, [{"x": 0, "y": 0, "w": w, "h": h}], "natural", _AllSkin())
    assert np.any(out != rgb, axis=2)[60:140, 60:140].mean() > 0.5
