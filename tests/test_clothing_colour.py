"""Camera JPEG registration and the exact limits on rich clothing changes."""
from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from rawglow import clothing_colour as colour
from rawglow.people_colour import camera_skin_pixels, face_oval, face_region


def test_camera_alignment_recovers_moved_landmarks():
    texture = np.random.default_rng(84).integers(0, 256, (430, 590), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), 0)
    camera = np.repeat(texture[..., None], 3, axis=-1)
    expected = np.float32([[1, 0, 8], [0, 1, -6]])
    master = cv2.warpAffine(camera, expected, (590, 430)).astype(np.uint16) * 257
    warp, record = colour.align_camera(camera, master)
    assert np.allclose(warp, expected, atol=.15)
    assert record["inliers"] >= 20


def _scene(seed=84, shape=(860, 1180)):
    texture = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    return np.repeat(cv2.GaussianBlur(texture, (7, 7), 0)[..., None], 3, axis=-1)


def _register(scene, camera_from_master, camera_size):
    """Camera = master resampled by `camera_from_master`; returns master, camera."""
    camera = cv2.warpAffine(scene, camera_from_master, camera_size, flags=cv2.INTER_AREA)
    return scene.astype(np.uint16) * 257, camera


def _check(warp, camera_from_master, master_shape, tolerance):
    """Master points sent to the camera and back by `warp` land where they started."""
    h, w = master_shape[:2]
    points = np.float64([[x, y] for x in (.3 * w, .5 * w, .7 * w) for y in (.4 * h, .5 * h, .6 * h)])
    in_camera = points @ camera_from_master[:, :2].T + camera_from_master[:, 2]
    back = in_camera @ np.asarray(warp)[:, :2].T + np.asarray(warp)[:, 2]
    np.testing.assert_allclose(back, points, atol=tolerance)


def test_camera_alignment_accepts_a_slightly_wider_small_preview():
    scene = _scene()
    # The preview shows 5% more of the scene and is only 640 px wide.
    s = 640 / 1180 / 1.05
    camera_from_master = np.float64([[s, 0, 320 - s * 590], [0, s, 217 - s * 430]])
    master, camera = _register(scene, camera_from_master, (640, 434))
    warp, record = colour.align_camera(camera, master)
    _check(warp, camera_from_master, master.shape, tolerance=2.5)
    assert record["coverage"] > .85


def test_camera_alignment_accepts_a_16_9_preview_of_a_3_2_master():
    scene = _scene()
    s = 1600 / 1180
    camera_from_master = np.float64([[s, 0, 0], [0, s, -s * (860 - 1180 * 9 / 16) / 2]])
    master, camera = _register(scene, camera_from_master, (1600, 900))
    warp, record = colour.align_camera(camera, master)
    _check(warp, camera_from_master, master.shape, tolerance=1.5)
    assert .75 < record["coverage"] < .9
    _, valid = colour.camera_rgb_strip(camera, warp, 1180, 0, 860)
    assert valid[430].all() and not valid[0].any() and not valid[-1].any()


def test_thin_uncovered_border_still_compares_with_the_preview_edge():
    # A preview 3% narrower than the master leaves a ~1.5% border on every side.
    camera = np.zeros((300, 400, 3), np.uint8)
    warp = np.float64([[.97 * 1000 / 400, 0, 15], [0, .97 * 1000 / 400, 11]])
    valid = colour.camera_valid(camera.shape, warp, (1000, 750))
    assert valid.all()
    far = colour.camera_valid(camera.shape, np.float64([[1, 0, 300], [0, 1, 200]]), (1000, 750))
    assert not far[0].any() and far[400, 500]


def test_black_letterbox_around_a_phone_preview_is_trimmed():
    scene = _scene()[:300, :400]
    boxed = np.zeros((380, 520, 3), np.uint8)
    boxed[40:340, 60:460] = scene
    boxed[0, :2] = 200           # a stray bright pixel in the band is ignored
    assert np.array_equal(colour.trim_black_border(boxed), scene)
    dark = np.zeros((300, 400, 3), np.uint8)
    dark[:, :100] = scene[:, :100]       # mostly black scene: kept whole
    assert colour.trim_black_border(dark).shape == dark.shape


def test_the_landmark_fit_does_not_depend_on_their_order():
    # Lens correction bends the frame, so no similarity suits every landmark, and a fifth match wrongly.
    rng = np.random.default_rng(5)
    source = rng.uniform((0, 0), (1000, 667), (400, 2))
    centred = source - (500, 333)
    bend = 1 + .03 * (centred ** 2).sum(axis=1, keepdims=True) / 600 ** 2
    target = centred * bend + (500, 333) + rng.normal(0, 1, source.shape)
    target[:80] = rng.uniform((0, 0), (1000, 667), (80, 2))
    orders = [rng.permutation(len(source)) for _ in range(12)]

    single = [int(cv2.estimateAffinePartial2D(source[o], target[o], ransacReprojThreshold=3.)[1].sum())
              for o in orders]
    steady = [colour._fit_landmarks(source[o], target[o], 3.)[1] for o in orders]

    assert max(single) - min(single) > 20
    assert max(steady) - min(steady) <= 4
    assert min(steady) >= max(single)


def _bend(scene, amount):
    """The scene as a lens leaves it: points move outward with the square of their radius."""
    height, width = scene.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    cx, cy = (width - 1) / 2, (height - 1) / 2
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (cx ** 2 + cy ** 2)
    return cv2.remap(scene, cx + (x - cx) * (1 + amount * r2), cy + (y - cy) * (1 + amount * r2), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("amount", [-.025, .025])
@pytest.mark.parametrize("scale", [1, .6])
def test_a_camera_jpeg_with_other_lens_distortion_is_straightened(amount, scale):
    scene = _scene()
    master = scene.astype(np.uint16) * 257
    camera = cv2.resize(_bend(scene, amount), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    straight, record = colour.straighten_camera(camera, master)

    assert record["status"] == "straightened" and record["max_shift"] > .004
    assert straight.shape == camera.shape and straight.dtype == np.uint8

    def corner_error(picture):
        warp, _ = colour.align_camera(picture, master)
        rgb, _ = colour.camera_rgb_strip(picture, warp, scene.shape[1], 0, scene.shape[0])
        blurred = [cv2.GaussianBlur(p, (0, 0), 2).astype(np.float32) for p in (rgb, scene)]
        difference = np.abs(blurred[0] - blurred[1])
        return np.mean([difference[a, b].mean() for a in (np.s_[30:150], np.s_[-150:-30])
                        for b in (np.s_[30:150], np.s_[-150:-30])])

    assert corner_error(straight) < .4 * corner_error(camera)


def test_a_camera_jpeg_that_agrees_or_shows_something_else_is_left_alone():
    scene = _scene()
    master = scene.astype(np.uint16) * 257
    same, record = colour.straighten_camera(scene, master)
    assert same is scene and record["status"] == "already_straight"
    other = _scene(2)
    same, record = colour.straighten_camera(other, master)
    assert same is other and record["status"] in {"no_landmarks", "no_agreement", "too_few_landmarks"}


def test_unrelated_landmarks_still_do_not_agree():
    rng = np.random.default_rng(6)
    points = rng.uniform((0, 0), (1000, 667), (2, 60, 2))
    assert colour._fit_landmarks(*points, 3.)[1] < .3 * 60


def test_camera_alignment_rejects_a_different_scene():
    master = _scene(1).astype(np.uint16) * 257
    with pytest.raises(colour.AlignmentError):
        colour.align_camera(_scene(2), master)


def test_mismatched_camera_leaves_n3b_master_exactly_unchanged():
    master = np.full((128, 192, 3), 23000, np.uint16)
    original = master.tobytes()
    camera = np.zeros((128, 192, 3), np.uint8)
    labels = np.full((32, 48), colour.PERSON, np.uint8)
    audit = colour.finish_clothing(master, labels, [], lambda: camera)
    assert audit["status"] == "fallback_n3b"
    assert "landmarks" in audit["reason"]
    assert audit["changed_pixels"] == 0
    assert audit["vivid_clothing"]["changed_pixels"] == 0
    assert master.tobytes() == original


def test_pale_cap_and_vivid_pixels_already_under_the_limit(monkeypatch):
    camera = np.empty((128, 192, 3), np.uint8)
    camera[:, :128] = [145, 153, 161]
    camera[:, 128:] = [85, 155, 230]
    master = np.empty((128, 192, 3), np.uint16)
    master[:] = np.array([97, 145, 225], np.uint16) * 257
    before = master.copy()
    labels = np.full((128, 192), colour.PERSON, np.uint8)
    labels[:20] = 2
    face = {"x": 48, "y": 42, "w": 22, "h": 21}
    fake_warp = np.array([[1., 0, 0], [0, 1., 0]])
    monkeypatch.setattr(colour, "align_camera", lambda *_: (fake_warp, {"matches": 30, "inliers": 30}))
    audit = colour.finish_clothing(master, labels, [face], lambda: camera)
    assert audit["status"] == "applied"
    assert audit["changed_pixels"] > 0
    assert np.array_equal(master[:, 128:], before[:, 128:])
    assert np.array_equal(master[:20], before[:20])
    # Blue inside a face box is limited exactly like the blue around it.
    assert np.all(master[42:63, 48:70] == master[90, 80])
    cam = colour.oklab(camera[90, 80], 255)
    old = colour.oklab(before[90, 80], 65535)
    new = colour.oklab(master[90, 80], 65535)
    cam_c = np.linalg.norm(cam[1:])
    assert 0 < cam_c < .06 < np.linalg.norm(old[1:])
    assert 1.29 * cam_c < np.linalg.norm(new[1:]) <= 1.3 * cam_c
    np.testing.assert_allclose(new[0], old[0], atol=2e-5)


def test_vivid_cap_reuses_alignment_and_preserves_skin_background_and_hue(monkeypatch):
    camera = np.full((112, 160, 3), [130, 155, 220], np.uint8)
    camera[:, 105:] = [185, 135, 104]
    master = np.full(camera.shape, [42, 94, 238], np.uint16) * 257
    master[:, 105:] = np.uint16([216, 68, 45]) * 257
    before = master.copy()
    labels = np.full(camera.shape[:2], colour.PERSON, np.uint8)
    labels[:18] = 4
    faces = [{"x": 18, "y": 49, "w": 13, "h": 17}]
    warp = np.float64([[1, 0, 0], [0, 1, 0]])
    calls = []

    def read():
        calls.append("read")
        return camera

    def register(preview, _master):
        assert preview is camera
        calls.append("align")
        return warp, {"camera_to_master": warp.tolist(), "matches": 31, "inliers": 28}

    monkeypatch.setattr(colour, "align_camera", register)
    audit = colour.finish_clothing(master, labels, faces, read)

    assert calls == ["read", "align"]
    vivid = audit["vivid_clothing"]
    assert vivid["policy"] == colour.VIVID_POLICY and vivid["changed_pixels"] > 0
    assert audit["camera_to_master"] == warp.tolist()
    assert camera_skin_pixels(colour.oklab(camera[80, 120], 255))
    np.testing.assert_array_equal(master[:, 105:], before[:, 105:])
    np.testing.assert_array_equal(master[:18], before[:18])
    assert np.all(master[face_region(master.shape, faces[0])] == master[80, 80])

    camera_lab = colour.oklab(camera[80, 80], 255)
    old_lab = colour.oklab(before[80, 80], 65535)
    new_lab = colour.oklab(master[80, 80], 65535)
    cap = colour.VIVID_MAX_RATIO * np.linalg.norm(camera_lab[1:])
    assert np.linalg.norm(old_lab[1:]) > cap
    assert cap - .0001 < np.linalg.norm(new_lab[1:]) <= cap
    np.testing.assert_allclose(new_lab[0], old_lab[0], atol=2e-5)
    np.testing.assert_allclose(new_lab[1:] / np.linalg.norm(new_lab[1:]),
                               old_lab[1:] / np.linalg.norm(old_lab[1:]), atol=1e-4)


def limited(master, camera, faces, monkeypatch):
    labels = np.full(master.shape[:2], colour.PERSON, np.uint8)
    monkeypatch.setattr(colour, "align_camera", lambda *_: (np.float64([[1, 0, 0], [0, 1, 0]]), {"matches": 30, "inliers": 30}))
    out = master.copy()
    return out, colour.finish_clothing(out, labels, faces, lambda: camera)


def test_backlit_face_keeps_warm_colour_but_hair_rim_and_collar_in_its_box_do_not(monkeypatch):
    camera = np.full((400, 400, 3), [74, 72, 74], np.uint8)  # backlit: the camera JPEG is nearly grey
    master = np.full(camera.shape, [150, 112, 100], np.uint16) * 257
    master[:130] = np.uint16([30, 62, 110]) * 257  # hair, partly inside the oval
    master[210:230, 180:220] = np.uint16([170, 72, 92]) * 257  # lips
    face = {"x": 130, "y": 100, "w": 140, "h": 180}
    out, audit = limited(master, camera, [face], monkeypatch)

    assert audit["face_policy"] == "face-oval-camera-colour-v1"
    np.testing.assert_array_equal(out[150:270, 180:220], master[150:270, 180:220])
    np.testing.assert_array_equal(out[104:122, 190:210], out[20:38, 190:210])  # hair inside equals hair outside
    assert np.any(out[110, 200] != master[110, 200])
    np.testing.assert_array_equal(out[270:300, 112:130], out[330:360, 112:130])  # box corner equals the body below


def test_face_box_leaves_no_straight_edge(monkeypatch):
    camera = np.full((400, 400, 3), [74, 72, 74], np.uint8)
    master = np.full(camera.shape, [150, 112, 100], np.uint16) * 257
    face = {"x": 130, "y": 100, "w": 140, "h": 180}
    out, _ = limited(master, camera, [face], monkeypatch)
    chroma = np.linalg.norm(colour.oklab(out, 65535)[..., 1:], axis=-1)
    step = max(np.abs(np.diff(chroma, axis=0)).max(), np.abs(np.diff(chroma, axis=1)).max())
    drop = chroma[190, 200] - chroma[390, 200]
    assert drop > .02 and step < .15 * drop


def test_photos_without_faces_keep_the_frozen_limit(monkeypatch):
    rng = np.random.default_rng(7)
    camera = rng.integers(60, 200, (64, 96, 3), dtype=np.uint8)
    master = rng.integers(9000, 60000, camera.shape, dtype=np.uint16)
    out, _ = limited(master, camera, [], monkeypatch)
    lab, reference = colour.oklab(out, 65535), colour.oklab(camera, 255)
    chroma, limit = np.linalg.norm(lab[..., 1:], axis=-1), np.linalg.norm(reference[..., 1:], axis=-1)
    pale = limit < colour.CAMERA_CUTOFF
    assert pale.any() and np.all(chroma[pale] <= colour.MAX_RATIO * limit[pale] + 2e-4)


def test_face_oval_at_and_beyond_the_canvas():
    region, oval = face_oval((100, 100), {"x": -20, "y": 40, "w": 40, "h": 50})
    assert oval.shape == (region[0].stop - region[0].start, region[1].stop - region[1].start)
    assert oval[24, 0] == 1 and oval[0, -1] == 0
    for x in (-500, 500):
        region, oval = face_oval((100, 100), {"x": x, "y": 40, "w": 40, "h": 50})
        assert oval.size == 0 and np.zeros((100, 100))[region].shape == oval.shape


def test_reads_embedded_jpeg_and_uses_raw_orientation_if_needed(monkeypatch):
    buffer = BytesIO()
    image = Image.new("RGB", (96, 64), (145, 153, 161))
    image.save(buffer, "JPEG")
    outputs = {"-PreviewImage": buffer.getvalue(), "-s3": b"6\n"}
    monkeypatch.setattr("subprocess.run",
                        lambda args, **kwargs: SimpleNamespace(stdout=outputs[args[2] if args[1] == "-b" else args[1]]))
    result = colour.embedded_camera_jpeg("test-exiftool", "image.ARW")
    assert result.shape == (96, 64, 3)


def _preview(monkeypatch, image):
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=95)
    outputs = {"-PreviewImage": buffer.getvalue(), "-s3": b"1\n"}
    monkeypatch.setattr("subprocess.run",
                        lambda args, **kwargs: SimpleNamespace(stdout=outputs[args[2] if args[1] == "-b" else args[1]]))


def test_black_and_white_camera_jpeg_is_not_a_colour_reference(monkeypatch):
    grey = np.tile(np.linspace(0, 255, 96, dtype=np.uint8), (64, 1))
    _preview(monkeypatch, Image.fromarray(np.dstack([grey] * 3)))
    with pytest.raises(colour.AlignmentError, match="black and white"):
        colour.embedded_camera_jpeg("test-exiftool", "image.RAF")
    _preview(monkeypatch, Image.fromarray(grey, "L"))
    with pytest.raises(colour.AlignmentError, match="black and white"):
        colour.embedded_camera_jpeg("test-exiftool", "image.RAF")


def test_muted_colour_camera_jpeg_is_still_a_reference(monkeypatch):
    rng = np.random.default_rng(0)
    base = np.full((64, 96, 3), (120, 124, 130), np.uint8)
    base[40:, 60:] = (170, 120, 100)  # one small patch of skin-like colour
    noisy = np.clip(base + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    _preview(monkeypatch, Image.fromarray(noisy))
    assert colour.embedded_camera_jpeg("test-exiftool", "image.ARW").shape == (64, 96, 3)
