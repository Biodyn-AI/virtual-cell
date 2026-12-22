import numpy as np

from scripts.repeat_adipocyte_residual_transfer import apply_residual, fit_weight


def test_historical_residual_shrinks_and_selects_only_on_calibration():
    kinetic = np.array([-.8, .2, .5])
    historical = np.array([.4, -.2, .1])
    measured = kinetic + .75 * historical
    assert fit_weight(kinetic, historical, measured) == .75
    np.testing.assert_allclose(apply_residual(kinetic, historical, .75), measured)
    assert fit_weight(kinetic, np.zeros(3), measured) == 0.
