import pytest

from vhcell.islet_oxygen import predict_glucose_oxygen


def test_stable_basal_and_geometric_increment():
    assert predict_glucose_oxygen([10.0, 10.0], 12.0, 13.0) == pytest.approx(1.356)


def test_drift_uses_registered_four_point_clock_and_preserves_units():
    basal = [10.0 + 0.1 * (t - 26.89) for t in (1.38, 9.88, 18.39, 26.89)]
    expected = (12.0 + 17 * 0.05 + (1.0 - 8.5 * 0.05) * 0.56) / (sum(basal) / 4)
    assert predict_glucose_oxygen(basal, 11.0, 12.0) == pytest.approx(expected)
    assert predict_glucose_oxygen([2 * v for v in basal], 22.0, 24.0) == pytest.approx(expected)


@pytest.mark.parametrize('basal,first,last', [
    ([1.0], 2.0, 3.0),
    ([0.0, 0.0], 2.0, 3.0),
    ([1.0, float('nan')], 2.0, 3.0),
    ([1.0, 1.0], 2.0, float('inf')),
])
def test_requires_complete_registered_input(basal, first, last):
    with pytest.raises(ValueError):
        predict_glucose_oxygen(basal, first, last)
