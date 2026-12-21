"""Explicit regional look opt-in reproduces the frozen research-stage swap."""

import copy
import hashlib

import numpy as np
import pytest

from rawglow import look
from rawglow import regional_chroma as regional


def regional_recipe():
    return {"policy": "regional-multiscale-chroma-research-v2", "cell": 512,
            "minimum_samples": 128, "sample_step": 4,
            "native_highpass_sizes": [3, 5, 9],
            "native_repeat_lags": list(range(4, 17)),
            "lightness_centres": [.0625, .1875, .3125, .4375,
                                  .5625, .6875, .8125, .9375],
            "strip_rows": 256}


def scene():
    rng = np.random.default_rng(249)
    rgb = np.full((128, 320, 3), (.25, .21, .17), np.float32)
    rgb[:, 160:] = (.85, .84, .82)
    rgb += rng.normal(0, .012, rgb.shape).astype(np.float32)
    return np.rint(np.clip(rgb, 0, 1) * 65535).astype(np.uint16)


def test_omitted_none_and_explicit_audit_keep_legacy_pixels_and_audit(monkeypatch):
    image = scene()
    original = image.copy()
    legacy = look._denoise_chroma
    calls = []

    def observed(ab, light, params, long_side):
        calls.append(long_side)
        return legacy(ab, light, params, long_side)

    monkeypatch.setattr(look, "_denoise_chroma", observed)
    base, baseline = look.apply_look(image, look.LOOK_V1, reference_median=.3)
    explicit, audit = look.apply_look(image, look.LOOK_V1, reference_median=.3,
                                     regional_chroma=None)
    audited, extra = look.apply_look(image, look.LOOK_V1, reference_median=.3,
                                     regional_chroma=None, audit_chroma_stage=True)
    np.testing.assert_array_equal(base, explicit)
    np.testing.assert_array_equal(base, audited)
    np.testing.assert_array_equal(image, original)
    assert baseline == audit
    assert "regional_chroma" not in baseline and "chroma_stage" not in baseline
    assert extra.pop("chroma_stage")["lightness_unchanged"] is True
    assert extra == baseline and calls == [320, 320, 320]


def test_explicit_regional_matches_original_research_hook_pixel_for_pixel(monkeypatch):
    image = scene()
    params = {**look.LOOK_V1, "chroma_denoise_sigma": .02}
    expected_stage = {}

    def frozen_hook(ab, light, params, long_side):
        expected_stage["input_ab_sha256"] = hashlib.sha256(memoryview(ab)).hexdigest()
        expected_stage["input_L_sha256"] = hashlib.sha256(memoryview(light)).hexdigest()
        value, audit = regional.denoise_regional(
            ab, light, params["chroma_denoise_sigma"] * long_side,
            params["chroma_denoise_threshold"])
        ab[:] = value
        return audit["mean_absolute_change"]

    original = look._denoise_chroma
    with monkeypatch.context() as patch:
        patch.setattr(look, "_denoise_chroma", frozen_hook)
        expected, old_audit = look.apply_look(image, params, reference_median=.3)
    actual, new_audit = look.apply_look(image, params, reference_median=.3,
                                       regional_chroma=regional_recipe(),
                                       audit_chroma_stage=True)
    np.testing.assert_array_equal(actual, expected)
    assert look._denoise_chroma is original
    detailed = new_audit.pop("regional_chroma")
    stage = new_audit.pop("chroma_stage")
    assert new_audit == old_audit
    assert detailed["parameters"] == regional_recipe()
    assert detailed["quality_approved"] is False
    assert detailed["lightness_unchanged"] is True
    for key, digest in expected_stage.items():
        assert detailed[key] == stage[key] == digest
    assert stage["output_L_sha256"] == stage["input_L_sha256"]


def test_paired_paths_hash_identical_inputs_without_global_replacement():
    image = scene()
    function = look._denoise_chroma
    _, control = look.apply_look(image, look.LOOK_V1, audit_chroma_stage=True)
    _, candidate = look.apply_look(image, look.LOOK_V1, regional_chroma=regional_recipe(),
                                   audit_chroma_stage=True)
    assert control["chroma_stage"] == candidate["chroma_stage"]
    assert look._denoise_chroma is function
    assert "regional_chroma" not in control


@pytest.mark.parametrize("change", [
    lambda value: value.pop("minimum_samples"),
    lambda value: value.update(extra=True),
    lambda value: value.update(policy="regional-v1"),
    lambda value: value.update(cell=256),
    lambda value: value.update(cell=512.0),
    lambda value: value.update(strip_rows=True),
    lambda value: value.update(sample_step=8),
    lambda value: value.update(native_highpass_sizes=[3, 5]),
    lambda value: value.update(native_repeat_lags=tuple(range(4, 17))),
    lambda value: value.update(lightness_centres=[float("nan")] * 8),
])
def test_partial_changed_or_mistyped_recipe_refused_before_pixels(change):
    recipe = regional_recipe()
    change(recipe)

    class UnreadableImage:
        def __array__(self, *args, **kwargs):
            raise AssertionError("invalid recipe must be rejected before pixel access")

    with pytest.raises(ValueError, match="complete frozen"):
        look.apply_look(UnreadableImage(), look.LOOK_V1, regional_chroma=recipe)


@pytest.mark.parametrize("bad", [None, 0, 1, "true", np.bool_(True)])
def test_stage_audit_flag_requires_real_bool(bad):
    with pytest.raises(TypeError, match="must be a bool"):
        look.apply_look(scene(), look.LOOK_V1, audit_chroma_stage=bad)


def test_recipe_copy_does_not_share_mutable_lists():
    recipe = regional_recipe()
    saved = copy.deepcopy(recipe)
    clean = look.validate_regional_chroma(recipe)
    clean["native_repeat_lags"].append(17)
    assert recipe == saved


def test_changed_loaded_estimator_constants_refused(monkeypatch):
    monkeypatch.setattr(regional, "SAMPLE_STEP", 8)
    with pytest.raises(ValueError, match="implementation differs"):
        look.apply_look(scene(), look.LOOK_V1, regional_chroma=regional_recipe())


@pytest.mark.parametrize("regional_enabled", [False, True])
def test_lightness_mutation_in_chroma_stage_fails_closed(monkeypatch, regional_enabled):
    image = scene()
    saved = image.copy()
    if regional_enabled:
        def broken(ab, light, *args, **kwargs):
            light[0, 0] += .01
            return ab.copy(), {"mean_absolute_change": 0.}

        monkeypatch.setattr(regional, "denoise_regional", broken)
    else:
        def broken(ab, light, *args):
            light[0, 0] += .01
            return 0.

        monkeypatch.setattr(look, "_denoise_chroma", broken)
    with pytest.raises(ValueError, match="changed stage lightness"):
        look.apply_look(image, look.LOOK_V1, audit_chroma_stage=True,
                        regional_chroma=regional_recipe() if regional_enabled else None)
    np.testing.assert_array_equal(image, saved)
