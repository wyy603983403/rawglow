"""Person matte: pinned model, authors' input sizing, output contract (fake network)."""

import numpy as np
import pytest

from rawglow import matte


def test_input_size_follows_authors_rule():
    assert matte.model_input_size(900, 1350) == (512, 768)
    assert matte.model_input_size(6022, 4024) == (736, 512)
    with pytest.raises(ValueError):
        matte.model_input_size(20, 400)


def test_model_record_refuses_other_files(tmp_path):
    fake = tmp_path / matte.MODNET_NAME
    fake.write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        matte.model_record(fake)


class _Session:
    def __init__(self, shape):
        self.shape, self.seen = shape, None

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})()]

    def run(self, outputs, feed):
        self.seen = feed["input"]
        return [np.full(self.shape, 0.7, np.float32)]


def test_person_matte_preprocesses_and_checks_output():
    rgb = np.full((900, 1350, 3), 255, np.uint8)
    net = _Session((1, 1, 512, 768))
    out = matte.person_matte(rgb, None, session=net)
    assert out.shape == (512, 768) and np.allclose(out, 0.7)
    assert net.seen.shape == (1, 3, 512, 768) and np.allclose(net.seen, 1.0)
    with pytest.raises(ValueError, match="unexpected"):
        matte.person_matte(rgb, None, session=_Session((1, 1, 10, 10)))
    with pytest.raises(ValueError):
        matte.person_matte(rgb.astype(np.uint16), None, session=net)
