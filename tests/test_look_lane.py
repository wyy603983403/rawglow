"""Look lane inside the real run_batch orchestration: identity, master, metadata guard."""

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from rawglow import faces, look, look_lane, matte
from rawglow.colab_jobs import MANIFEST_NAME
from tests.test_colab_jobs import COMMIT, raw, rig  # noqa: F401 - fixture reuse


class FakeTool:
    def __init__(self, *, drop=None, corrupt=False, bad_xmp=False):
        self.drop, self.corrupt, self.bad_xmp, self.copied = drop, corrupt, bad_xmp, []

    def version(self):
        return "13.99-test"

    def copy(self, source, target):
        self.copied.append((source.name, target.name))
        if self.corrupt:
            data = tifffile.imread(target)
            data[0, 0, 0] ^= 1
            tifffile.imwrite(target, data, photometric="rgb")

    def read(self, path):
        master = "image" in path.name
        tags = {"IFD0:Make": "SONY", "ExifIFD:ISO": 100, "XMP-darktable:XmpVersion": 5,
                "IFD0:StripOffsets": hash(path.name) % 997,
                "ExifIFD:MaxApertureValue": 3.5 if master else 3.50300670606376}
        if not master:
            tags["IFD0:DistortionCorrParams"] = "16 9 0 -16"
        if self.drop and master:
            tags.pop(self.drop)
        return tags

    def xmp_packet(self, path):
        return b"<x:xmpmeta/>" if not (self.bad_xmp and "image" in path.name) else b"<other/>"


@pytest.fixture
def look_rig(rig, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(faces, "model_record", lambda p: {"name": "yunet", "sha256": "a" * 64})
    monkeypatch.setattr(matte, "model_record", lambda p: {"name": "modnet", "sha256": "b" * 64})
    monkeypatch.setattr(faces, "detect_faces", lambda px, model: [
        {"x": 10.0, "y": 1.0, "w": 40.0, "h": 4.0}])
    monkeypatch.setattr(matte, "person_matte", lambda rgb8, model: np.ones((8, 8), np.float32))
    monkeypatch.setattr(look_lane, "camera_reference_median", lambda raw_path: 0.3)

    def run(tool=None, shadow_denoise=None, retouch="off", **kwargs):
        spec = {"params": look.LOOK_V1, "face_model": tmp_path / "y.onnx",
                "matte_model": tmp_path / "m.onnx", "metadata_tool": tool or FakeTool(),
                "shadow_denoise": shadow_denoise, "retouch": retouch}
        return rig.run(look=spec, **kwargs)
    rig.run_look = run
    return rig


def test_look_lane_writes_new_master_with_its_own_identity(look_rig):
    raw(look_rig)
    tool = FakeTool()
    report = look_rig.run_look(tool)
    assert len(report["completed"]) == 1
    manifest = json.loads(next(look_rig.outputs.glob(f"*/{MANIFEST_NAME}")).read_bytes())
    recipe = manifest["job"]["payload"]["recipe"]
    assert recipe["mode"] == "native_cpu_look"
    assert [m["name"] for m in recipe["models"]] == ["yunet", "modnet"]
    assert recipe["pipeline"]["look"] == look.LOOK_V1
    assert "exposure_lift" not in recipe["pipeline"] and "gamut" not in recipe["pipeline"]
    assert "face_fill" not in recipe["pipeline"]
    assert recipe["pipeline"]["metadata_copy"]["version"] == "13.99-test"
    master = next(look_rig.outputs.glob("*/image.tif"))
    out = tifffile.imread(master)
    assert out.dtype == np.uint16 and out.shape == look_rig.pixels.shape
    assert not np.array_equal(out, look_rig.pixels)          # the look changed pixels
    with tifffile.TiffFile(master) as image:
        assert bytes(image.pages[0].tags[34675].value) == look_rig.icc
    sidecar = json.loads(master.with_suffix(".json").read_bytes())
    meta = sidecar["metadata"]
    assert sidecar["quality_approved"] is False and meta["tags_matched"] == 4
    assert meta["not_carried_raw_only"] == ["IFD0:DistortionCorrParams"]
    assert meta["float_reencoded"] == ["ExifIFD:MaxApertureValue"]
    assert sidecar["look_audit"]["faces"] and tool.copied == [("source.tif", "image.tif")]
    stages = sidecar["look_audit"]["stage_seconds"]
    assert set(stages) == {"develop", "decode", "faces", "modnet", "oneformer", "look", "retouch",
                           "clothing", "sky", "write_tiff", "metadata", "write_png", "verify"}
    assert all(seconds >= 0 for seconds in stages.values())
    assert stages["oneformer"] == stages["retouch"] == stages["clothing"] == stages["sky"] == 0
    assert "stage_seconds" not in recipe["pipeline"]


def test_look_and_baseline_jobs_never_share_identity(look_rig):
    raw(look_rig)
    look_rig.run_look()
    baseline = look_rig.run()
    ids = {json.loads(p.read_bytes())["job"]["id"]
           for p in look_rig.outputs.glob(f"*/{MANIFEST_NAME}")}
    assert len(ids) == 2 and len(baseline["completed"]) == 1


def test_shadow_denoise_is_recipe_bound_and_resume_does_not_reuse_old_master(look_rig):
    from rawglow.shadow_denoise import SHADOW_DENOISE_V1

    raw(look_rig)
    look_rig.run_look()
    look_rig.run_look(shadow_denoise=SHADOW_DENOISE_V1)
    changed = {**SHADOW_DENOISE_V1, "luminance_strength": .3}
    look_rig.run_look(shadow_denoise=changed)
    look_rig.run_look(shadow_denoise=changed)
    assert len(look_rig.exported) == 3
    recipes = [json.loads(p.read_bytes())["job"]["payload"]["recipe"]["pipeline"]
               for p in look_rig.outputs.glob(f"*/{MANIFEST_NAME}")]
    assert len(recipes) == 3
    assert sum("shadow_denoise" not in r for r in recipes) == 1
    assert {r["shadow_denoise"]["params"]["luminance_strength"] for r in recipes
            if "shadow_denoise" in r} == {.45, .3}
    for path in look_rig.outputs.glob("*/image.json"):
        audit = json.loads(path.read_bytes())["look_audit"]
        assert audit["quality_approved"] is False


@pytest.mark.parametrize("tool, message", [
    (FakeTool(drop="ExifIFD:ISO"), "EXIF/XMP not carried"),
    (FakeTool(bad_xmp=True), "XMP packet not carried"),
    (FakeTool(corrupt=True), "changed the master pixels")])
def test_metadata_must_carry_over_and_pixels_must_survive(look_rig, tool, message, capsys):
    raw(look_rig)
    with pytest.raises(RuntimeError, match="1 failed"):
        look_rig.run_look(tool)
    assert message in capsys.readouterr().out


def test_incomplete_look_spec_is_refused(look_rig):
    raw(look_rig)
    with pytest.raises(ValueError, match="look needs"):
        look_rig.run(look={"params": look.LOOK_V1})


@pytest.mark.parametrize("with_person", [False, True])
def test_scene_model_is_checked_and_used_on_the_native_look(look_rig, monkeypatch, tmp_path, with_person):
    from rawglow import clothing_colour, oneformer

    root = tmp_path / "oneformer"
    rich = {"params": look.LOOK_PRESETS["rich"], "face_model": tmp_path / "yunet",
            "matte_model": tmp_path / "modnet", "protect_people": True, "scene_model": root,
            "metadata_tool": FakeTool()}
    raw(look_rig)
    with pytest.raises(ValueError, match="OneFormer file unavailable"):
        look_rig.run(look=rich)
    identity = {"name": oneformer.MODEL, "sha256": "c" * 64, "device": "cpu"}
    monkeypatch.setattr(oneformer, "model_record", lambda path, device: identity)
    calls = []

    def segmenter(path, device):
        assert path == root and device == "cpu"

        def segment(rgb):
            calls.append(rgb.shape)
            label = 12 if with_person else 0
            return np.full(rgb.shape[:2], label, np.uint8), {"device": device}

        return segment

    monkeypatch.setattr(oneformer, "OneFormer", segmenter)
    reads = []

    def unmatchable_jpeg(binary, path):
        reads.append(path)
        return np.zeros((2, 2, 3), np.uint8)

    monkeypatch.setattr(FakeTool, "binary", "synthetic", raising=False)
    monkeypatch.setattr(clothing_colour, "embedded_camera_jpeg", unmatchable_jpeg)
    look_rig.run(look=rich)
    assert calls == [look_rig.pixels.shape]
    marker = json.loads(next(look_rig.outputs.glob("*/completion.json")).read_bytes())
    recipe = marker["job"]["payload"]["recipe"]
    assert recipe["models"][-1] == identity
    assert recipe["pipeline"]["scene_colour"]["device"] == "cpu"
    assert recipe["pipeline"]["body_skin_colour"] == "camera-jpeg-body-skin-hue-v1"
    assert recipe["pipeline"]["face_hue"] == "camera-jpeg-face-hue-v1"
    assert recipe["pipeline"]["face_skip"] == look.FACE_CAMERA_POLICY
    # One read for the washed-out face check, one shared by the face skip and the scene steps.
    assert len(reads) <= 2
    image = json.loads(next(look_rig.outputs.glob("*/image.json")).read_bytes())
    assert image["look_audit"]["scene_inference"] == {"device": "cpu"}
    assert image["look_audit"]["mean_sky_weight"] == 0
    assert image["quality_approved"] is False
    clothing = image["look_audit"]["clothing_colour"]
    assert clothing["status"] == ("fallback_n3b" if with_person else "no_person")
    assert clothing["changed_pixels"] == 0
    body = image["look_audit"]["body_skin_colour"]
    assert body["status"] == ("no_reference" if with_person else "no_person")
    assert body["changed_pixels"] == 0
    if with_person:
        assert clothing["reason"]
        assert body["reason"] == clothing["reason"]


def test_float_tolerance_is_only_for_rational_reencoding():
    assert look_lane._same(3.50300670606376, 3.50000000956431)
    assert not look_lane._same(3.5, 3.6)
    assert not look_lane._same(100, 101) and not look_lane._same("SONY", "SONY ")
    assert not look_lane._same(True, 1.0)


def test_long_decimal_strings_from_exiftool_compare_as_numbers():
    # Pixel 6 DNG: exiftool -j writes ShutterSpeedValue as a string.
    assert look_lane._same("0.00833046070813607", "0.00833046070236183", look_lane.APEX_REL_TOLERANCE)
    assert look_lane._same("0.00833046070813607", 0.0083304607)
    assert not look_lane._same("0.0083", "0.0091")
    assert not look_lane._same("0232", "0230") and not look_lane._same("1.0 beta", "1.0 betb")


def test_apex_tags_get_a_wider_but_still_tight_tolerance():
    assert look_lane._same(1.8, 1.79, look_lane.APEX_REL_TOLERANCE)
    assert not look_lane._same(1.8, 1.79)                       # ordinary float tolerance
    assert not look_lane._same(1.8, 2.0, look_lane.APEX_REL_TOLERANCE)

def test_no_face_retouch_leaves_pixels_and_non_timing_metadata_identical(look_rig, monkeypatch):
    from rawglow import portrait_retouch

    monkeypatch.setattr(faces, "detect_faces", lambda *_: [])
    monkeypatch.setattr(portrait_retouch, "PortraitModels", lambda *_: pytest.fail("loaded models"))
    raw(look_rig)
    look_rig.run_look(retouch="off")
    look_rig.run_look(retouch="natural")
    for filename in ("image.tif", "image.png", "image.json"):
        paths = list(look_rig.outputs.glob("*/" + filename))
        assert len(paths) == 2
        if filename == "image.json":
            # The existing source audit records the absolute attempt directory,
            # which necessarily differs for two job IDs.
            a, b = (json.loads(path.read_bytes()) for path in paths)
            for audit in (a, b):
                assert Path(audit["source_context"].pop("developed")).name == "source.tif"
                assert audit["look_audit"].pop("stage_seconds")["retouch"] == 0
            assert a == b
        else:
            assert paths[0].read_bytes() == paths[1].read_bytes()


def test_portrait_missing_models_fails_on_detected_face(look_rig, capsys):
    raw(look_rig)
    with pytest.raises(RuntimeError, match="1 failed"):
        look_rig.run_look(retouch="natural")
    assert "Could not load local portrait models on cpu" in capsys.readouterr().out


def test_no_face_same_paths_give_identical_pixels_and_non_timing_metadata(look_rig, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rawglow.colab_native import _process_look

    monkeypatch.setattr(faces, "detect_faces", lambda *_: [])
    context = SimpleNamespace(original=tmp_path / "source.ARW", developed=tmp_path / "source.tif",
                              working_icc=look_rig.icc, input_icc=look_rig.icc,
                              decode=lambda _: (look_rig.pixels.astype(np.float32) / 65535, {}),
                              audit=lambda: {"developed": str(tmp_path / "source.tif")})
    spec = {"params": look.LOOK_PRESETS["rich"], "protect_people": True, "face_model": "face",
            "matte_model": "matte", "shadow_denoise": None, "tool": FakeTool()}
    def run(options, profile):
        _process_look(context.developed, tmp_path / "image", context,
                      {"retouch_profile": profile}, options)
        sidecar = json.loads((tmp_path / "image.json").read_bytes())
        assert sidecar["look_audit"].pop("stage_seconds")["retouch"] == 0
        return (tmp_path / "image.tif").read_bytes(), (tmp_path / "image.png").read_bytes(), sidecar
    before = run(spec, "none")
    after = run({**spec, "retoucher": lambda *_: pytest.fail("unexpected inference")},
                {"style": "natural"})
    assert before == after


@pytest.mark.parametrize("style,child,amount", [
    ("natural", False, .30), ("strong", False, .60),
    ("natural", True, .15), ("strong", True, .30),
])
def test_p1d_strength_preserves_mean_and_high_frequency(style, child, amount):
    from rawglow.portrait_retouch import render

    class Skin:
        def analyse(self, rgb, face):
            return (0, 0, 96, 96), (0, 0, 96), np.ones((96, 96), np.float32), np.ones((96, 96), bool), child

    yy, xx = np.mgrid[:96, :96]
    light = .6 + .07 * np.sin(xx / 12) + .008 * (-1.) ** (yy + xx)
    lab = np.stack((light, np.full_like(light, .035), np.full_like(light, .026)), axis=-1)
    rgb = np.rint(look.srgb_encode(look._to_linear(lab))*65535).astype(np.uint16)
    out, faces_audit = render(rgb, [{"x": 0, "y": 0, "w": 96, "h": 96}], style, Skin())
    new = look._to_lab(look.srgb_decode(out.astype(np.float32)/65535))
    assert faces_audit[0]["effective_strength"] == amount
    assert abs(new[..., 0].mean()-light.mean()) < 1e-5
    assert np.max(np.abs(new[..., 1:]-lab[..., 1:])) < 3e-5
    assert new[30:66,30:66,0].std() < light[30:66,30:66].std()
    checker = (-1.) ** (yy+xx)
    assert abs(np.mean((new[30:66,30:66,0]-light[30:66,30:66])*checker[30:66,30:66])) < 1e-5


def test_red_dot_repair_leaves_dark_brown_mark_alone():
    from rawglow.portrait_retouch import spot_offsets
    lab = np.full((150,150,3), [.60,.04,.03], np.float32)
    yy,xx = np.ogrid[:150,:150]
    red = (xx-40)**2+(yy-70)**2 < 25
    brown = (xx-100)**2+(yy-70)**2 < 25
    lab[red] += [-.025,.04,0]
    lab[brown] += [-.12,.015,.02]
    offsets,count = spot_offsets(lab,np.ones((150,150),np.float32),500)
    assert count == 1 and offsets[red,0].min() < -.03
    assert not offsets[brown].any()
