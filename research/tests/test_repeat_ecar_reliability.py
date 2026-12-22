import numpy as np
import pytest

from scripts.repeat_ecar_reliability import adjust, indicators


def test_reversing_wells_or_keeping_equal_instability():
    x = np.array([[10., 2., 1., 1., 0., 0., 2., 5.], [10., 2., 1., 1., 2., 0., 3., 5.]])
    y = np.array([14., 11.])
    # No expected difference. The first well has steadier oxygen than the second.
    assert adjust(x, y) == pytest.approx(.2)
    assert adjust(x[::-1], y[::-1]) == pytest.approx(.2)
    x[0, 4] = -2.
    assert adjust(x, y) == 0.


def test_adjustment_handles_a_measured_gradient_and_rejects_missing_values():
    x = np.arange(32.).reshape(4, 8)
    np.testing.assert_array_equal(indicators(x)[:, 7], abs(x[:, 4])/2.)
    y = np.array([50., 52.])
    gain = adjust(x[:2], y)
    assert gain == pytest.approx((2-8-8-.3*2)*.1*(4**2-12**2)/(2+4**2+12**2))
    x[0, 4] = np.nan
    with pytest.raises(ValueError):
        adjust(x[:2], y)
