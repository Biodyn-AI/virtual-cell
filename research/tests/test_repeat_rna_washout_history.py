import numpy as np
from scipy.linalg import expm

from repeat_rna_washout_history import retention, calibrate


def test_sequential_pools_agree_with_matrix_exponential_at_equal_and_unequal_rates():
    rates = np.array([.19, .2, .2 + 1e-12, 1.4, 10.])
    for t in (0., 2., 4.):
        answers = [expm(t * np.array([[-.2, 0.], [k, -k]])) @ np.ones(2) for k in rates]
        np.testing.assert_allclose(retention(t, rates, .2), np.array(answers)[:, 1], atol=2e-13)
        np.testing.assert_allclose(retention(t, rates, np.inf), np.exp(-rates*t))


def test_earlier_measurements_recover_clearance_or_scale():
    rate = np.geomspace(.04, .6, 250)
    for h, scale in ((.8, 1.), (np.inf, 2.3)):
        raw = -np.log(retention(2., rate*scale, h))
        found, factor, _ = calibrate(raw, rate, 'effective')
        np.testing.assert_allclose(factor, scale, rtol=2e-9)
        np.testing.assert_allclose(found, h, rtol=2e-9)
