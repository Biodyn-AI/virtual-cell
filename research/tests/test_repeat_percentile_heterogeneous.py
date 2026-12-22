import numpy as np
import pytest

from scripts.repeat_percentile_heterogeneous import _adjust, predict, variance
from scripts.repeat_percentile_strength import predict as strength


def sample():
    rng = np.random.default_rng(250)
    x, y = rng.integers(10, size=(2, 128, 6))
    query = rng.integers(10, size=(23, 6))
    direct, count = rng.uniform(.25, .75, size=(2, 151, 6))
    return x, y, query, direct, count


def test_variance_includes_the_last_bin_and_ties():
    # For two occupied bins their midranks differ by exactly half, regardless
    # of the total mass in each.  A deterministic draw has zero variance.
    p = np.linspace(0, 1, 128)[:, None] * np.ones((1, 6))
    cdf = np.repeat(p[..., None], 64, axis=-1)
    np.testing.assert_allclose(variance(cdf), p*(1-p)/4, atol=1e-14)
    cdf[:, :, -1] = 0
    with pytest.raises(ValueError):
        variance(cdf)
    with pytest.raises(ValueError):
        variance(np.ones((127, 6, 64)))


def test_weighted_intercept_matches_constrained_solve():
    rng = np.random.default_rng(250)
    features = rng.normal(size=(25, 4))
    covariance = features @ features.T + np.diag(np.geomspace(.01, .24, 25))
    response = rng.normal(size=25)
    cross = rng.normal(size=(7, 4)) @ features.T
    ones = np.ones((25, 1))
    constrained = np.block([[covariance, ones], [ones.T, np.zeros((1, 1))]])
    coef = np.linalg.solve(constrained, np.r_[response, 0.])
    expected = cross @ coef[:-1] + coef[-1]
    np.testing.assert_allclose(_adjust(covariance, response, cross), expected, atol=1e-11)


def test_constant_noise_reproduces_strength_including_zero_variance():
    args = sample()
    expected = strength(*args)[0]['strength']
    uniform = np.broadcast_to(np.linspace(0, .1, 6), (128, 6))
    forecasts = predict(*args, uniform)
    assert set(forecasts) == {'noise_constant', 'noise_rotated', 'noise_local'}
    for prediction in forecasts.values():
        np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-12)


def test_rotation_changes_only_the_reference_variance_assignment():
    args = sample()
    v = np.random.default_rng(250).uniform(0, .1, (128, 6))
    forecasts = predict(*args, v)
    shifted = predict(*args, np.roll(v, 1, axis=0)*np.linspace(.1, 1, 6))
    np.testing.assert_allclose(forecasts['noise_rotated'], shifted['noise_local'], atol=1e-12)
    np.testing.assert_allclose(forecasts['noise_constant'], shifted['noise_constant'], atol=1e-12)
    assert not np.allclose(forecasts['noise_local'], forecasts['noise_rotated'])
    assert not np.allclose(forecasts['noise_local'], forecasts['noise_constant'])
    for prediction in forecasts.values():
        assert prediction.shape == (23, 6) and 0 <= prediction.min() <= prediction.max() <= 1


def test_only_finite_nonnegative_reference_variances_are_accepted():
    for v in (np.ones((151, 6)), np.full((128, 6), np.nan), -np.ones((128, 6))):
        with pytest.raises(ValueError):
            predict(*sample(), v)
