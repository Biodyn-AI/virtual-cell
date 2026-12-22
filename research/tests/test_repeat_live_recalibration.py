"""Direct checks of time weights, probability intervals and constrained fitting."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear

from scripts.repeat_live_recalibration import ARMS, design, fit, mass


def test_time_weights():
    fields = np.array([4, 4, 4, 6, 6, 1])
    hours = np.array([60., 36., 36., 48., 24., 24.])
    np.testing.assert_allclose(mass(fields, hours), [1., .5, .5, 4/3, 2/3, 2.])
    np.testing.assert_allclose(mass(fields, hours, uniform=True), [2/3, 2/3, 2/3, 1., 1., 2.])


def test_segments_and_neutral_prior():
    rng = np.random.default_rng(83)
    x = rng.random((12, 10))
    x[:5, 0] = [0., .02, .10, .40, 1.]
    for arm in ARMS:
        z, prior, lower = design(x, arm)
        shift = int(arm != 'origin')
        assert np.all(lower[shift:] == 0.)
        if shift:
            assert lower[0] == -np.inf
            np.testing.assert_array_equal(z[:, 0], .02)
        expected = x[:, 2:7].mean(1) if arm == 'historical' else x[:, 7:] @ [.25, .25, .5]
        np.testing.assert_allclose(z @ prior, expected)
        if arm == 'recalibrated':
            for j, p in enumerate(x.T):
                for i, risk in enumerate(p):
                    limits = [0., .02, .1, .4, 1.]
                    parts = [max(0., min(risk, b)-a) for a,b in zip(limits, limits[1:])]
                    np.testing.assert_allclose(z[i, 1+4*j:5+4*j], parts)


def test_fit_matches_direct_bounded_least_squares():
    rng = np.random.default_rng(331)
    x = rng.random((72, 10))**3
    field = np.arange(len(x)) % 5
    hour = 24.+2*(np.arange(len(x)) % 12)
    y = (rng.random(len(x)) < x[:, 2]**2)
    for arm in ARMS:
        a, start, lower = design(x, arm)
        scale = np.sqrt(mass(field, hour, uniform=arm == 'uniform'))
        penalty = np.sqrt({'weak': .01, 'strong': 1.}.get(arm, .1))
        augmented = np.vstack([scale[:,None]*a, penalty*np.eye(len(start))])
        rhs = np.r_[scale*y, penalty*start]
        direct = lsq_linear(augmented, rhs, bounds=(lower, np.inf), method='bvls', tol=1e-13)
        assert direct.success
        np.testing.assert_allclose(fit(x, y, field, hour, arm), direct.x, atol=1e-9, rtol=0.)
    with pytest.raises(ValueError):
        design(x+1., 'recalibrated')
