from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_two_segments_of_the_published_broken_axis():
    from score_rb_late import percent_at_pixel
    assert percent_at_pixel(534, "lower") == pytest.approx(20)
    assert percent_at_pixel(471.25, "upper") == pytest.approx(75)
    with pytest.raises(ValueError):
        percent_at_pixel(518, "break")
