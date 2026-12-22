"""Check the profile fit against constrained regression and perturbed held donors."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from scripts.repeat_citrate_root import forecast


def samples():
    rng = np.random.default_rng(42)
    donors = np.array([3, 3, 3, 4, 4, 7, 9, 9, 10, 10])
    x = rng.random((len(donors), 17))
    x[:, 2] = 0.
    p = rng.dirichlet(np.ones(6), len(donors))
    y = .4*p+.6*rng.dirichlet(np.ones(6), len(donors))
    y[0, 1] = 0.
    y /= y.sum(1, keepdims=True)
    return x, y, p, donors, donors == 9


def test_square_root_prediction_matches_explicit_weighted_least_squares():
    x, y, prior, d, held = samples()
    estimated, beta = forecast(x, y, prior, d, held)
    z = np.sqrt(x)
    w = np.array([1./np.sum(d == k) for k in d[~held]])
    w /= w.sum()
    z -= w @ z[~held]
    sd = np.sqrt(w @ (z[~held]**2))
    z /= np.where(sd > 1e-12, sd, 1.)
    z = np.column_stack((np.ones(len(z)), z))
    aug = np.vstack((np.sqrt(w)[:, None]*z[~held], np.sqrt(2.)*np.eye(z.shape[1])[1:]))
    def cost(b, prediction=False):
        delta = np.sqrt(y[~held])-b*np.sqrt(prior[~held])
        target = np.vstack((np.sqrt(w)[:, None]*delta, np.zeros((17, 6))))
        slopes = np.linalg.lstsq(aug, target, rcond=None)[0]
        if prediction:
            p = (z[held] @ slopes+b*np.sqrt(prior[held])).clip(0.)**2
            return p/p.sum(1, keepdims=True)
        return np.square(aug @ slopes-target).sum()
    opt = minimize_scalar(cost, bounds=(0, 1), method='bounded', options={'xatol': 1e-12})
    assert beta == pytest.approx(opt.x, abs=1.e-7)
    np.testing.assert_allclose(estimated, cost(opt.x, True), atol=1e-7)


def test_no_held_outcomes_or_replicate_weight_leakage():
    x, y, prior, d, held = samples()
    p, beta = forecast(x, y, prior, d, held)
    y[held] = np.nan
    np.testing.assert_array_equal(forecast(x, y, prior, d, held)[0], p)
    idx = np.r_[np.arange(len(x)), np.flatnonzero(d == 3)]
    duplicate, w = forecast(x[idx], y[idx], prior[idx], d[idx], held[idx])
    np.testing.assert_allclose(duplicate, p, atol=1.e-12)
    assert w == pytest.approx(beta)
    with pytest.raises(ValueError):
        forecast(x, y, prior, d, np.arange(len(x)) == 1)


def test_precursor_can_be_disabled_and_constant_input_is_finite():
    x, y, prior, d, held = samples()
    a, beta = forecast(x*0, y, prior, d, held, anchor=False)
    b, _ = forecast(x*0, y, prior[::-1], d, held, anchor=False)
    np.testing.assert_array_equal(a, b)
    assert beta == 0.
    assert np.min(a) >= 0
    np.testing.assert_allclose(a.sum(1), 1.)
