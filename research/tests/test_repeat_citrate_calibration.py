import numpy as np

from scripts.repeat_citrate_calibration import correct_by_donor


def test_changed_donor_outcomes_cannot_influence_their_own_calibration():
    donors = np.array(['a', 'a', 'b', 'c'])
    forecasts = np.tile([.8, .15, .05], (4, 2, 1))
    truth = np.tile([.8, .13, .07], (4, 1))
    initial = correct_by_donor(forecasts, truth, donors)
    truth[:2, 1:] = [.02, .18]
    changed = correct_by_donor(forecasts, truth, donors)
    np.testing.assert_allclose(initial[:2], changed[:2])
    np.testing.assert_allclose(changed[2:, 0], np.tile([.8, .075, .125], (2, 1)))


def test_shape_correction_stays_nonnegative_and_preserves_input_m0():
    donors = np.array(['a', 'a', 'b', 'c'])
    forecasts = np.array([[[1., 0, 0]], [[.92, .08, 0]], [[.4, 0, .6]], [[.8, .2, 0]]])
    truth = np.array([[1., 0, 0], [.92, .08, 0], [.4, .6, 0], [.8, 0., .2]])
    out = correct_by_donor(forecasts, truth, donors)
    np.testing.assert_allclose(out[:, :, 0], forecasts[:, :, 0])
    np.testing.assert_allclose(out.sum(axis=2), 1)
    assert np.min(out) >= 0
