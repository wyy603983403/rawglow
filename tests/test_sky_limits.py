"""Sky limit pixels, protection and native recipe wiring on synthetic inputs."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rawglow import backlit_subject, bright_faces, colab_native, look, matte, oneformer, sky_limits
from rawglow import look_cuda as lc
from rawglow.clothing_colour import oklab
from rawglow.colab_jobs import job_identity
from tests.test_look_cuda import cuda_colour_double  # noqa: F401
from tests.test_look_lane import FakeTool, look_rig, raw, rig  # noqa: F401


def identity_alignment(_camera, _master):
    warp = np.float64([[1, 0, 0], [0, 1, 0]])
    return warp, {"camera_to_master": warp.tolist(), "matches": 42, "inliers": 38}


def test_sky_clamps_lightness_and_chroma_and_leaves_other_pixels_exact(monkeypatch):
    monkeypatch.setattr(sky_limits, "align_camera", identity_alignment)
    shape = (80, 100, 3)
    master = np.full(shape, [70 * 257, 110 * 257, 215 * 257], np.uint16)
    before = master.copy()
    camera = np.full(shape, [155, 173, 197], np.uint8)
    labels = np.full(shape[:2], 4, np.uint8)
    labels[:57] = 2
    labels[2:21, 75:93] = 12
    matte_mask = np.zeros(shape[:2], np.float32)
    matte_mask[29:47, 74:91] = .8
    face = {"x": 16, "y": 20, "w": 7, "h": 8}

    audit = sky_limits.finish_sky(master, labels, [face], matte_mask, lambda: camera)

    assert audit["status"] == "applied" and audit["changed_pixels"] > 0
    assert audit["policy"] == sky_limits.POLICY
    beyond = labels != 2
    beyond[57:57 + int(sky_limits.SKYLINE_REACH)] = False  # Sky-blue pixels just past the labels.
    np.testing.assert_array_equal(master[beyond], before[beyond])
    np.testing.assert_array_equal(master[matte_mask > 0], before[matte_mask > 0])
    face_slice = np.s_[20:28, 16:23]  # Nobody segmented this face: its box stays whole.
    np.testing.assert_array_equal(master[face_slice], before[face_slice])
    camera_l, camera_a, camera_b = oklab(camera[25, 50], 255)
    old_l, old_a, old_b = oklab(before[25, 50], 65535)
    fixed_l, fixed_a, fixed_b = oklab(master[25, 50], 65535)
    assert camera_l - old_l > .05
    assert np.hypot(old_a, old_b) > 1.30 * np.hypot(camera_a, camera_b)
    assert fixed_l == pytest.approx(camera_l - .05, abs=.0002)
    assert np.hypot(fixed_a, fixed_b) == pytest.approx(1.30 * np.hypot(camera_a, camera_b), abs=.0002)
    assert not np.array_equal(master[55, 50], master[25, 50])  # Fades inward from the skyline.


def test_sky_colour_is_limited_up_to_people_while_lightness_still_fades(monkeypatch):
    monkeypatch.setattr(sky_limits, "align_camera", identity_alignment)
    shape = (80, 100, 3)
    master = np.full(shape, [70 * 257, 110 * 257, 215 * 257], np.uint16)
    before = master.copy()
    camera = np.full(shape, [155, 173, 197], np.uint8)
    labels = np.full(shape[:2], 2, np.uint8)
    labels[:, 60:] = 12

    sky_limits.finish_sky(master, labels, [], None, lambda: camera)

    np.testing.assert_array_equal(master[:, 60:], before[:, 60:])
    lab, old = oklab(master[40], 65535), oklab(before[40, 0], 65535)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    cap = 1.30 * np.hypot(*oklab(camera[0, 0], 255)[1:])
    np.testing.assert_allclose(chroma[:60], cap, atol=.0003)  # No blue rim beside the person.
    # One pixel off the outline the lightness is still nearly untouched.
    full_lift = lab[30, 0] - old[0]
    assert full_lift > .05
    assert lab[59, 0] - old[0] < .15 * full_lift
    assert np.all(np.diff(lab[50:60, 0]) <= 1e-4)


def test_blue_beside_hair_that_only_the_matte_found_is_limited(monkeypatch):
    monkeypatch.setattr(sky_limits, "align_camera", identity_alignment)
    shape = (80, 100, 3)
    master = np.full(shape, [70 * 257, 110 * 257, 215 * 257], np.uint16)
    camera = np.full(shape, [155, 173, 197], np.uint8)
    master[:, 62:], camera[:, 62:] = [9000, 9500, 14000], [30, 32, 45]  # Dark, slightly blue hair.
    before = master.copy()
    labels = np.full(shape[:2], 2, np.uint8)
    labels[:, 64:] = 12  # The labels miss four columns of the person that the matte has.
    matte_mask = np.zeros(shape[:2], np.float32)
    matte_mask[:, 60:] = .8

    sky_limits.finish_sky(master, labels, [], matte_mask, lambda: camera)

    np.testing.assert_array_equal(master[:, 62:], before[:, 62:])
    lab, old = oklab(master[40, 60:62], 65535), oklab(before[40, 60:62], 65535)
    cap = 1.30 * np.hypot(*oklab(camera[0, 0], 255)[1:])
    excess, before_excess = (np.hypot(x[:, 1], x[:, 2]) - cap for x in (lab, old))
    assert (excess < .3 * before_excess).all()
    np.testing.assert_allclose(lab[:, 0], old[:, 0], atol=.0003)  # Only the colour changes.


def test_sky_colour_is_limited_across_a_coarse_skyline_but_trees_are_not(monkeypatch):
    monkeypatch.setattr(sky_limits, "align_camera", identity_alignment)
    shape = (80, 100, 3)
    blue, green = [70 * 257, 110 * 257, 215 * 257], [60 * 257, 120 * 257, 40 * 257]
    master = np.full(shape, blue, np.uint16)
    camera = np.full(shape, [155, 173, 197], np.uint8)
    labels = np.full(shape[:2], 4, np.uint8)
    labels[:40] = 2  # The labels stop two rows short of the real skyline on the left ...
    master[42:, :50] = green
    camera[42:, :50] = [70, 90, 60]
    master[38:, 50:] = green  # ... and run two rows into the tree on the right.
    camera[38:, 50:] = [70, 90, 60]
    before = master.copy()

    sky_limits.finish_sky(master, labels, [], None, lambda: camera)

    chroma = np.hypot(*oklab(master[:, 20], 65535)[:, 1:].T)
    old = np.hypot(*oklab(before[:1, 0], 65535)[0, 1:])
    cap = 1.30 * np.hypot(*oklab(camera[0, 0], 255)[1:])
    np.testing.assert_allclose(chroma[:40], cap, atol=.0003)
    assert np.all(chroma[40:42] < cap + .3 * (old - cap))
    np.testing.assert_array_equal(master[42:], before[42:])
    # Lightness is never lifted outside the labelled sky.
    assert np.all(np.abs(oklab(master[40:42, 20], 65535)[:, 0] - oklab(before[40:42, 20], 65535)[:, 0]) < .002)


@pytest.mark.parametrize(("tiny", "status"), [(False, "no_sky"), (True, "no_accepted_sky")])
def test_absent_or_tiny_sky_leaves_image_bytes_and_skips_reference(tiny, status):
    master = np.full((80, 100, 3), 24000, np.uint16)
    raw_pixels = master.tobytes()
    labels = np.full(master.shape[:2], 4, np.uint8)
    if tiny:
        labels[:3, :3] = 2
    audit = sky_limits.finish_sky(master, labels, [], None, lambda: pytest.fail("camera read without sky"))
    assert audit["status"] == status and audit["changed_pixels"] == 0
    assert master.tobytes() == raw_pixels


def test_alignment_failure_leaves_sky_unchanged():
    master = np.full((80, 100, 3), 9000, np.uint16)
    original = master.tobytes()
    sky = np.full(master.shape[:2], 2, np.uint8)
    audit = sky_limits.finish_sky(master, sky, [], None, lambda: np.zeros((2, 2, 3), np.uint8))
    assert audit["status"] == "no_reference" and audit["reason"]
    assert master.tobytes() == original


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("jpeg_available", [True, False], ids=["available", "missing"])
def test_native_look_runs_the_sky_limits_and_binds_its_recipe(
        look_rig, monkeypatch, tmp_path, backend, jpeg_available, cuda_colour_double):  # noqa: F811
    from rawglow import clothing_colour

    reads = []
    matting_inputs = []

    def segment(rgb):
        labels = np.full(rgb.shape[:2], 4, np.uint8)
        labels[:, :rgb.shape[1] // 2] = 2
        labels[:, rgb.shape[1] * 3 // 4:] = 12
        return labels, {"device": "cuda:0" if backend == "cuda" else "cpu"}

    def embedded_jpeg(binary, source):
        reads.append((binary, source.name))
        if not jpeg_available:
            raise clothing_colour.AlignmentError("missing synthetic JPEG")
        return np.full(look_rig.pixels.shape, [225, 228, 230], np.uint8)

    def person_matte(rgb, *args):
        matting_inputs.append(rgb)
        return np.zeros((8, 8), np.float32)

    monkeypatch.setattr(oneformer, "OneFormer", lambda *args: segment)
    monkeypatch.setattr(oneformer, "model_record", lambda path, device: {"name": oneformer.MODEL, "device": device})
    monkeypatch.setattr(matte, "model_record", lambda path: {
        "name": "modnet", "sha256": "b" * 64, "runtime": "onnxruntime_cpu_1.31.0"})
    monkeypatch.setattr(matte, "person_matte", person_matte)
    monkeypatch.setattr(clothing_colour, "align_camera", identity_alignment)
    monkeypatch.setattr(sky_limits, "align_camera", identity_alignment)
    monkeypatch.setattr(FakeTool, "binary", "synthetic", raising=False)
    monkeypatch.setattr(clothing_colour, "embedded_camera_jpeg", embedded_jpeg)
    config = {"params": look.LOOK_PRESETS["rich"], "face_model": tmp_path / "yunet",
              "matte_model": tmp_path / "modnet", "protect_people": True,
              "scene_model": tmp_path / "oneformer", "metadata_tool": FakeTool()}
    opts = {}
    if backend == "cuda":
        monkeypatch.setattr(lc, "prepare", lambda **kw: SimpleNamespace(
            record={"backend": "cuda"}, recheck=lambda: None, preflight={"device_verified": True},
            person_matte=lambda rgb: (person_matte(rgb), {"device_verified": True})))
        monkeypatch.setattr(colab_native, "verify_install", lambda *args, **kwargs: None)
        monkeypatch.setattr(colab_native, "install_record_identity", lambda record: {"synthetic": True})
        opts["darktable_install"] = {"wrapper": {"path": str(tmp_path / "darktable-cli")}}
    raw(look_rig)

    result = look_rig.run(look=config, backend=backend, **opts)

    assert len(result["completed"]) == 1 and not result["failed"]
    # Once to check for washed-out faces after developing, once for every look step.
    assert reads == [("synthetic", "test.ARW")] * 2
    job = json.loads(next(look_rig.outputs.glob("*/completion.json")).read_bytes())["job"]
    recipe = job["payload"]["recipe"]
    assert recipe["pipeline"]["sky_limits"] == sky_limits.POLICY
    assert recipe["pipeline"]["exposure_lift"] == look.LIFT_POLICY
    assert recipe["pipeline"]["face_fill"] == look.FILL_POLICY
    assert recipe["pipeline"]["lift_edges"] == look.EDGE_POLICY
    assert recipe["pipeline"]["vivid_clothing"] == clothing_colour.VIVID_POLICY
    assert recipe["pipeline"]["face_oval"] == clothing_colour.OVAL_POLICY
    assert recipe["pipeline"]["backlit_subject"] == backlit_subject.POLICY
    assert recipe["pipeline"]["bright_faces"] == bright_faces.POLICY
    old_recipe = copy.deepcopy(recipe)
    del old_recipe["pipeline"]["sky_limits"]
    assert job_identity(job["payload"]["source"], old_recipe)["id"] != job["id"]
    sidecar = json.loads(next(look_rig.outputs.glob("*/image.json")).read_bytes())
    assert sidecar["bright_faces"]["reduce_ev"] == 0
    audit = sidecar["look_audit"]
    backlit = audit["backlit_subject"]
    assert len(matting_inputs) == 2 and backlit["policy"] == backlit_subject.POLICY
    assert not backlit["triggered"] and backlit["changed_pixels"] == 0
    assert ("modnet" in backlit) == (backend == "cuda")
    sky = audit["sky_limits"]
    if jpeg_available:
        assert audit["clothing_colour"]["status"] == "applied"
        assert audit["body_skin_colour"]["status"] in {"applied", "no_skin"}
        assert sky["status"] == "applied" and sky["changed_pixels"] > 0
    else:
        assert audit["clothing_colour"]["status"] == "fallback_n3b"
        assert audit["body_skin_colour"]["status"] == sky["status"] == "no_reference"
        assert sky["reason"] == "missing synthetic JPEG"
    assert audit["stage_seconds"]["sky"] > 0 and "seconds" not in sky
    assert ("cuda_colour" in audit) == (backend == "cuda")
    assert sidecar["quality_approved"] is False
