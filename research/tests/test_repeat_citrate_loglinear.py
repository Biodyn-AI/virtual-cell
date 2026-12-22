"""Composition, held-donor exclusion and numerical checks."""
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scripts import repeat_citrate_loglinear as model


def panel():
    rng = np.random.default_rng(128)
    x = rng.random((14, 5))
    x[:, -1] = 1.
    y = rng.dirichlet(np.ones(6), len(x))
    basis = rng.dirichlet(np.ones(6), (len(x), 2))
    basis[2, 0] = [1., 0, 0, 0, 0, 0]
    donors = np.arange(len(x)) // 2
    return x, y, basis, rng.uniform(.03, 1, len(x)), donors


def test_derivative():
    x, y, basis, mass, _ = panel()
    theta = np.linspace(-1., 1., 32)
    def objective(t):
        return model.loss(t, x, y, np.log(.99*basis + .01/6), mass/mass.sum(), .1)
    numeric = approx_fprime(theta, lambda t: objective(t)[0], 1e-7)
    np.testing.assert_allclose(numeric, objective(theta)[1], rtol=0., atol=3e-8)


def test_symmetry_and_exclusion():
    x, y, b, m, d = panel()
    held = d == 1
    expected, info = model.forecast(x, y, b, m, d, held)
    assert info['gradient'] < 1e-8 and expected.min() > 0
    np.testing.assert_allclose(expected.sum(1), 1., rtol=0, atol=1e-14)
    y[held] = np.nan
    omitted, _ = model.forecast(x, y, b, m, d, held)
    np.testing.assert_array_equal(expected, omitted)
    rev, _ = model.forecast(x[::-1], y[::-1], b[::-1, ::-1], m[::-1], d[::-1], held[::-1])
    np.testing.assert_allclose(expected, rev[::-1], rtol=0., atol=1e-9)
    i = np.r_[np.arange(len(d)), 0, 1]
    repeated, _ = model.forecast(x[i], y[i], b[i], m[i], d[i], held[i])
    np.testing.assert_allclose(expected, repeated, rtol=0., atol=1e-9)
    held[2] = False
    with pytest.raises(ValueError):
        model.forecast(x, y, b, m, d, held)


def test_both_template_controls():
    x, y, b, m, d = panel()
    for template in ('absent', 'fixed'):
        q, info = model.forecast(x, y, b, m, d, d == 2, template=template)
        np.testing.assert_allclose(q.sum(1), 1., atol=1e-12)
        assert info['beta'] == ([.5, .5] if template == 'fixed' else [0., 0.])
