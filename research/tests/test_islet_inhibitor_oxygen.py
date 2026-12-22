import math

import pytest

from vhcell.islet_oxygen import predict_inhibited_islet_oxygen


@pytest.mark.parametrize(
    ("readings", "issued_ratio"),
    [
        ((68.6766666666667, 69.99, 45.6866666666667, 36.1466666666667), 0.39851652751376854),
        ((113.3721, 115.8468, 97.85934, 81.14669), 0.5242347017515572),
    ],
)
def test_matches_original_predictions_in_both_laboratories(readings, issued_ratio):
    assert predict_inhibited_islet_oxygen(*readings) == pytest.approx(issued_ratio, abs=1e-12)
    assert predict_inhibited_islet_oxygen(*(2 * x for x in readings)) == pytest.approx(issued_ratio, abs=1e-12)


@pytest.mark.parametrize("readings", [(0, 0, 1, 1), (-2, 1, 1, 1), (10, 11, math.nan, 9), (10, 11, 9, math.inf)])
def test_invalid_normalization_and_nonfinite_observations(readings):
    with pytest.raises(ValueError):
        predict_inhibited_islet_oxygen(*readings)
