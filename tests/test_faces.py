"""Face consensus for the look: multi-pass agreement, no single-pass hits, pinned model."""

import pytest

from rawglow import faces


def test_consensus_keeps_agreeing_boxes_and_drops_lone_hits():
    passes = {
        "a": [([100, 100, 40, 50], 0.9), ([500, 20, 30, 30], 0.7)],
        "b": [([102, 98, 42, 52], 0.8)],
        "c": [([98, 101, 40, 48], 0.95)],
        "d": [],
    }
    found = faces.consensus(passes, (400, 600))
    assert len(found) == 1
    face = found[0]
    assert face["passes"] == 3 and face["score"] == 0.95
    assert (face["x"], face["y"], face["w"], face["h"]) == (100.0, 100.0, 40.0, 50.0)


def test_consensus_clips_to_frame_and_needs_min_passes():
    passes = {"a": [([-10, -5, 40, 40], 0.9)], "b": [([-8, -4, 40, 40], 0.9)]}
    (face,) = faces.consensus(passes, (100, 100))
    assert face["x"] == 0.0 and face["y"] == 0.0 and face["w"] == 31.0
    assert faces.consensus(passes, (100, 100), min_passes=3) == []


def test_model_record_refuses_anything_but_the_pinned_file(tmp_path):
    fake = tmp_path / faces.YUNET_NAME
    fake.write_bytes(b"not the model")
    with pytest.raises(ValueError, match="SHA-256"):
        faces.model_record(fake)
    with pytest.raises(ValueError, match="regular file"):
        faces.model_record(tmp_path / "missing.onnx")


def test_consensus_returns_plain_json_types():
    import numpy as np

    from rawglow.colab_jobs import canonical_bytes

    passes = {"a": [(list(np.array([10.5, 20.0, 30.0, 40.0])), np.float32(0.9))],
              "b": [([10.0, 20.0, 30.0, 40.0], 0.8)]}
    found = faces.consensus(passes, (100, 100))
    assert all(type(v) in (float, int) for face in found for v in face.values())
    canonical_bytes(found)  # the job record format accepts it
