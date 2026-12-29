import numpy as np

from rawglow import look, scene_sky


def patch(colour):
    return np.broadcast_to(np.asarray(colour, np.uint16) * 257, (64, 96, 3)).copy()


def test_sky_off_without_detection_and_bounded_to_true_sky():
    blue = patch((120, 162, 198))
    labels = np.zeros(blue.shape[:2], dtype=np.uint8)
    rich = look.LOOK_PRESETS["rich"]
    no_sky = {**rich, "sky": 0}
    closed, audit = look.apply_look(blue, rich, protect_people=True, scene_labels=labels)
    disabled, _ = look.apply_look(blue, no_sky, protect_people=True, scene_labels=labels)
    np.testing.assert_array_equal(closed, disabled)
    assert audit["mean_sky_weight"] == 0

    labels[:, :48] = scene_sky.SKY
    active, audit = look.apply_look(blue, rich, protect_people=True, scene_labels=labels)
    disabled, _ = look.apply_look(blue, no_sky, protect_people=True, scene_labels=labels)
    np.testing.assert_array_equal(active[:, 47:], disabled[:, 47:])
    assert np.any(active[:, :32] != disabled[:, :32])
    assert audit["mean_sky_weight"] > 0


def test_scene_sky_feathers_inward_and_damps_subject_and_tree_edges():
    labels = np.full((64, 96), scene_sky.SKY, dtype=np.uint8)
    labels[:, 64:80] = scene_sky.TREE
    alpha = np.zeros_like(labels, dtype=np.float32)
    alpha[:, 20:34] = 1
    masks = scene_sky.scene_masks(labels, labels.shape, alpha)
    sky, contrast = masks["sky"], masks["detail"]
    assert np.all(sky[:, 20:34] == 0)
    assert sky[30, 34] == 0
    assert 0 < sky[30, 35] < sky[30, 42] == 1
    assert contrast[30, 19] < contrast[30, 12]
    assert contrast[30, 64] < contrast[30, 73]


def test_a_narrow_facade_reflection_does_not_activate_sky():
    labels = np.zeros((64, 96), np.uint8)
    labels[:18, -15:] = scene_sky.SKY
    masks = scene_sky.scene_masks(labels, labels.shape, None)
    assert masks["audit"]["ambiguous_facade_sky_components"] == 1
    assert masks["audit"]["raw_sky_fraction"] > 0
    assert not masks["sky"].any()


def test_high_chroma_reduction_leaves_sky_and_face_core_alone(monkeypatch):
    image = patch((194, 85, 204))
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    labels[:28, :] = scene_sky.SKY
    face = {"x": 44, "y": 35, "w": 18, "h": 16}
    params = {**look.LOOK_PRESETS["rich"], "sky": 0}
    with_n3, _ = look.apply_look(image, params, faces=[face], protect_people=True, scene_labels=labels)
    monkeypatch.setattr(scene_sky, "VIBRANCE_REDUCTION", 0)
    old_vibrance, _ = look.apply_look(image, params, faces=[face], protect_people=True, scene_labels=labels)
    np.testing.assert_array_equal(with_n3[:25], old_vibrance[:25])
    np.testing.assert_array_equal(with_n3[38:47, 46:60], old_vibrance[38:47, 46:60])
    assert np.any(with_n3[47:, :20] != old_vibrance[47:, :20])


def test_pale_clothing_gets_zero_vibrance_while_background_keeps_its_own():
    lab = np.broadcast_to(np.array([0.72, -0.02, -0.036], np.float32), (64, 96, 3))
    image = np.rint(look.srgb_encode(look._to_linear(lab)) * 65535).astype(np.uint16)
    labels = np.full((64, 96), 6, dtype=np.uint8)
    labels[:, :48] = scene_sky.PERSON
    rich = look.LOOK_PRESETS["rich"]
    n3b, _ = look.apply_look(image, rich, protect_people=True, scene_labels=labels)
    disabled, _ = look.apply_look(image, {**rich, "vibrance": 0}, protect_people=True, scene_labels=labels)
    np.testing.assert_array_equal(n3b[:, :44], disabled[:, :44])
    assert np.any(n3b[:, 55:] != disabled[:, 55:])


def test_a_missed_patch_of_clothing_is_not_given_background_vibrance():
    from rawglow.scene_sky import PERSON, scene_masks

    labels = np.zeros((200, 300), np.uint8)
    labels[30:190, 100:200] = PERSON
    labels[120:135, 130:146] = 5  # part of the dress taken for something else
    labels[60:75, 185:200] = 5  # another one at its edge
    masks = scene_masks(labels, (200, 300, 3), None)
    assert masks["clothing"][32:188, 102:192].min() == 1  # a notch keeps a shallow dent outside
    assert masks["clothing"][:, :95].max() == 0 and masks["clothing"][:, 205:].max() == 0
