from __future__ import annotations

import sqlite3
import struct

import numpy as np
import pytest
import tifffile

from rawglow import bright_faces, colab_native, look
from rawglow.look import srgb_encode
from rawglow.native_lens import reduce_exposure_in_library, verify_exposure_loaded

FACE = {"x": 100.0, "y": 80.0, "w": 120.0, "h": 160.0}
SKIN = np.array([1.45, .92, .62], np.float32)  # linear, luminance about 1


def _picture(face_luminance, dtype, *, colour=SKIN, size=(320, 480), surround=.02):
    height, width = size
    linear = np.full((height, width, 3), surround, np.float32)
    sy, sx = height / 320, width / 480
    linear[int(80 * sy):int(240 * sy), int(100 * sx):int(220 * sx)] = face_luminance * colour
    top = 65535 if dtype == np.uint16 else 255
    return np.rint(srgb_encode(np.clip(linear, 0, 1)) * top).astype(dtype)


def _plan(ours, camera, **options):
    return bright_faces.plan(_picture(ours, np.uint16), _picture(camera, np.uint8, **options), lambda _: [FACE])


def test_washed_out_face_asks_for_less_exposure_and_reaches_the_camera():
    audit = _plan(.61, .33, size=(160, 240))
    assert audit["status"] == "develop_darker"
    # Apply the planned EV on the same log-logistic curve: the face lands on the camera's.
    before, camera = audit["faces"][0]["developed"], audit["faces"][0]["camera"]
    odds = before / (1 - before) * 2 ** (-audit["reduce_ev"] * bright_faces.SIGMOID_CONTRAST)
    assert odds / (1 + odds) == pytest.approx(camera, abs=.01)


@pytest.mark.parametrize("ours, camera", [(.61, .61), (.61, .8), (.35, .15)])
def test_faces_like_the_camera_or_not_near_white_are_kept(ours, camera):
    assert _plan(ours, camera)["reduce_ev"] == 0


def test_reduction_is_continuous_and_bounded():
    values = [_plan(level, .2)["reduce_ev"] for level in np.arange(.44, .66, .02)]
    assert values[0] == 0 and values == sorted(values) and values[-1] <= bright_faces.MAX_EV


def test_detection_is_skipped_unless_something_is_brighter_than_the_camera():
    audit = bright_faces.plan(_picture(.61, np.uint16), _picture(.6, np.uint8),
                              lambda _: pytest.fail("no detection needed"))
    assert audit["status"] == "not_brighter_than_camera"


def test_other_framing_blue_objects_and_missing_faces_do_not_decide():
    assert _plan(.61, .33, size=(320, 400))["status"] == "camera_framing_differs"
    assert _plan(.61, .33, colour=np.array([.6, 1., 1.6], np.float32))["status"] == "faces_kept"
    audit = bright_faces.plan(_picture(.61, np.uint16), _picture(.33, np.uint8), lambda _: [])
    assert audit["status"] == "no_face" and audit["reduce_ev"] == 0


def _library(path, *, version=7, mode=0, entries=1):
    params = struct.pack("<i4f2i", mode, -.000244140625, .7, 50., -4., 1, 1)
    with sqlite3.connect(path) as db:
        db.execute("create table history (imgid integer, num integer, module integer, "
                   "operation text, op_params blob, enabled integer)")
        for num in range(entries):
            db.execute("insert into history values (1,?,?,'exposure',?,1)", (num, version, params))
        db.execute("insert into history values (1,9,10,'lens',x'00',1)")
    return path, params


def test_only_the_exposure_value_changes_in_the_library(tmp_path):
    path, params = _library(tmp_path / "library.db")
    assert reduce_exposure_in_library(path, 1.1) == {"default_ev": .7, "used_ev": -.4}
    with sqlite3.connect(path) as db:
        rows = db.execute("select operation, op_params from history order by num").fetchall()
    assert rows[1] == ("lens", b"\0")
    assert struct.unpack_from("<f", rows[0][1], 8)[0] == pytest.approx(-.4)
    assert rows[0][1][:8] + rows[0][1][12:] == params[:8] + params[12:]


@pytest.mark.parametrize("options", [{"version": 6}, {"mode": 1}, {"entries": 2}, {"entries": 0}])
def test_unexpected_exposure_history_is_refused(tmp_path, options):
    path, _ = _library(tmp_path / "library.db", **options)
    with pytest.raises(ValueError):
        reduce_exposure_in_library(path, 1.0)


def test_darktable_must_confirm_the_exposure_entry():
    log = ("[history] successfully loaded module exposure from history\n"
           "\tblendop v. 14:\tversion ok\tparams ok\n\tparams v. 7:\tversion ok\tparams ok")
    verify_exposure_loaded(log)
    with pytest.raises(ValueError, match="not confirmed"):
        verify_exposure_loaded(log.replace("exposure", "lens"))


def test_shadows_never_drop_below_the_camera_picture():
    ours = np.full((40, 40), .02, np.float32)
    lost = .5 * bright_faces.SIGMOID_CONTRAST
    lift = [bright_faces.shadow_lift_ev(ours, ours * 2 ** ev, .5) for ev in (-3., -.4, 0., 1.)]
    assert lift[0] == 0  # the camera is darker still: nothing to give back
    assert 0 < lift[1] < lost  # only down to the camera's level
    assert lift[2] == lift[3] == pytest.approx(lost)  # never brighter than the first development
    assert bright_faces.shadow_lift_ev(np.ones((40, 40)), ours, .5) == 0


def test_the_look_gives_back_shadows_but_not_the_bright_face():
    picture = _picture(.36, np.uint16, surround=.01)
    median = bright_faces.median_luminance(picture)
    assert median == pytest.approx(.01, rel=.01)
    params = look.LOOK_PRESETS["rich"]
    plain, _ = look.apply_look(picture, params, protect_people=True)
    lifted, audit = look.apply_look(picture, params, protect_people=True, reference_median=median * 2 ** .75)
    assert audit["exposure_gain"] == pytest.approx(2 ** .75, rel=.01)
    ratio = look.srgb_decode(lifted / 65535) @ look.LUMA / np.maximum(look.srgb_decode(plain / 65535) @ look.LUMA, 1e-5)
    assert np.median(ratio[:40]) > 1.5
    # The lift fades out smoothly, so a face just below white still moves by a few percent.
    assert np.median(ratio[120:200, 130:190]) == pytest.approx(1, abs=.1)


@pytest.mark.parametrize("reduce_ev", [0.0, 0.9])
def test_a_second_development_replaces_the_first_only_when_needed(tmp_path, monkeypatch, reduce_ev):
    calls = []

    def export(target, **options):
        calls.append(options)
        tifffile.imwrite(target, _picture(.3 if options else .6, np.uint16, surround=.01 if options else .02))
        return {"status": "lens_executed", **({"exposure": {"used_ev": -.2}} if options else {})}

    monkeypatch.setattr(colab_native, "_bright_face_plan",
                        lambda *_: {"reduce_ev": reduce_ev, "shadow_lift_ev": 1.0})
    destination = tmp_path / "source.tif"
    audit, bright = colab_native._develop_for_faces(export, tmp_path / "a.ARW", destination, {})
    assert audit == {"status": "lens_executed"}
    assert calls == ([{}, {"reduce_ev": .9}] if reduce_ev else [{}])
    median = bright_faces.median_luminance(tifffile.imread(destination))
    assert median == pytest.approx(.01 if reduce_ev else .02, rel=.02)
    assert ("exposure" in bright) == bool(reduce_ev)
    assert bright.get("minimum_reference_median") == (pytest.approx(2 * median) if reduce_ev else None)
    assert [p.name for p in tmp_path.iterdir()] == ["source.tif"]
