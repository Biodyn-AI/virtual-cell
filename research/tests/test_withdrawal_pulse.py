from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_finite_pulse_matches_step_difference_and_switch_limits():
    from withdrawal_pulse import basis, pulse
    coeff = np.array([1.25, -.25])
    assert pulse(coeff, [0.5, 4], 0, 2) == pytest.approx(0)
    assert pulse(coeff, [0.5, 4], 6, 0) == pytest.approx(basis([6], [.5,4])[0] @ coeff)
    assert pulse(coeff, [0.5, 4], 6, 2) == pytest.approx((basis([8], [.5,4])-basis([2], [.5,4]))[0] @ coeff)
    with pytest.raises(ValueError):
        pulse(coeff, [.5,4], -1, 3)


def test_equal_study_weight_survives_replication_of_dense_time_grid():
    from withdrawal_pulse import fit_coefficients
    a = fit_coefficients(np.array([[.2, .8]]), [1., 6.], [1.], [1.4], [2.])
    b = fit_coefficients(np.array([[.2, .8, .2, .8]]), [1.,6.,1.,6.], [1.], [1.4], [2.])
    assert a == pytest.approx(b)
