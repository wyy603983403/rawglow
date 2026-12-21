import pytest

from rawglow.portrait_age import child_fraction


@pytest.mark.parametrize(
    ("label", "expected"),
    [("01", 1), ("13-15", 1), ("16-20", 2 / 5), ("17", 1), ("18", 0), ("21-25", 0), ("90+", 0)],
)
def test_fraction_under_eighteen(label, expected):
    assert child_fraction(label) == expected
