import numpy as np
import pytest
from scripts.repeat_viability_center import prior, fit, predict, outside


def test_discrepancy_fades_with_effect_change():
    x = np.array([[[90., 70., 30.], [80., 60., 55.]]])
    z = np.array([54.])
    ref = x[0, 0, :, None] * x[0, 1, None, :]/100.
    # The unadjusted center is 42, so uniform transfer adds four points.
    for mode in ('blind', 'uniform', 'residual', 'local'):
        b, features = prior(x, z, [0], mode)
        assert tuple(features.shape) == (2, 1, 3, 3, 21)
        for i, j in np.ndindex(3, 3):
            d = abs(x[0, 0, i]-70.)+abs(x[0, 1, j]-60.)
            gain = 4.*np.exp(-d/50.) if mode == 'local' else 4. if mode == 'uniform' else 0.
            assert abs(float(b[0, i, j])*100-ref[i, j]-gain) < .00002
    with pytest.raises(ValueError):
        prior(x, np.array([np.nan]), [0], 'local')


def test_eight_only():
    values = np.arange(18.).reshape(2, 3, 3)
    expected = values.reshape(2, 9)[:, [0, 1, 2, 3, 5, 6, 7, 8]]
    values[:, 1, 1] = np.nan
    np.testing.assert_array_equal(outside(values), expected)
    with pytest.raises(ValueError):
        outside(values[:, 0])


def test_transpose_and_no_center_when_masked():
    rng = np.random.default_rng(133)
    x = rng.uniform(10, 126, (10, 2, 3))
    y = rng.uniform(0, 101, (10, 3, 3))
    mask = np.arange(10) % 2
    for mode in ('blind', 'uniform', 'residual', 'local'):
        weights = fit(x, y, np.arange(10), mask, mode, steps=3, seeds=(9,))
        v = predict(weights, x, y[:, 1, 1], mask, mode)
        reverse = predict(weights, x[:, ::-1], y[:, 1, 1], mask, mode)
        np.testing.assert_allclose(v, reverse.transpose(0, 2, 1), atol=3.e-5, rtol=0.)
        if mode == 'blind':
            change = y.copy()
            change[:, 1, 1] = 900.
            retrained = fit(x, change, np.arange(10), mask, mode, steps=3, seeds=(9,))
            other = predict(retrained, x, change[:, 1, 1], mask, mode)
            np.testing.assert_array_equal(other, v)
