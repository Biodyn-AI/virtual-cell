import numpy as np
from repeat_drug_covariate_calibration import density_weights, calibrate_quantiles


def test_matching_source_and_target_preserves_the_original_weights():
    x = np.arange(36, dtype=float).reshape(12, 3)
    weights = np.linspace(1., 2., len(x))
    got = density_weights(x, x, weights, weights, .5)
    np.testing.assert_allclose(got, weights / weights.sum(), atol=1e-10)


def test_target_shift_increases_the_weight_of_matching_conditions():
    source = np.arange(100, dtype=float)[:, None]
    target = np.arange(75, 100, dtype=float)[:, None]
    weights = density_weights(source, target, np.ones(100), np.ones(25), 1.)
    assert weights[-10:].mean() > 2 * weights[:10].mean()
    assert np.isclose(weights.sum(), 1.) and np.all(weights > 0)


def test_asymmetric_quantiles_preserve_order_and_translate_with_measurements():
    levels = np.array([.05,.25,.5,.75,.95])
    src = np.tile([-1.,-.3,0.,.2,2.], (100,1))
    target = np.tile([0.,.5,1.,1.4,4.], (5,1))
    y = np.linspace(-1.,3.,100)
    weights = np.ones(100)
    baseline = calibrate_quantiles(src, target, y, weights, levels)
    shifted = calibrate_quantiles(src+10, target+10, y+10, weights, levels)
    np.testing.assert_allclose(shifted, baseline+10)
    assert (np.diff(baseline,axis=1)>=0).all()
