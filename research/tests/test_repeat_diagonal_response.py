"""Independent probability and interpolation calculations for study 357."""
import numpy as np
from scipy.special import expit
from scipy.stats import t
from scipy.optimize import brentq
from scripts.repeat_diagonal_response import (
    T, cdf4, update, predictive, templates, bayes, interpolate, learned,
)


def test_t_integral_and_trivial_prior():
    grid = np.r_[np.linspace(-30, 30, 200), -1e10, 0, 1e10]
    np.testing.assert_allclose(cdf4(grid), t.cdf(grid, df=4), atol=3e-15, rtol=0.)
    posterior = update(np.ones((21, 4)), np.array([.1, .2, .4, .3]))
    np.testing.assert_allclose(posterior, [.1, .2, .4, .3], atol=1e-14)


def test_predictive_matches_direct_bayes():
    curves = np.array([[80., 76., 70., 30., 10.], [95., 85., 60., 55., 36.],
                       [90., 90., 90., 90., 90.]])
    scale = np.array([5., 10., 2.])
    prior = np.array([.3, .4, .3])
    x = np.array([[89., 80., 40., 33.], [88., 89., 89., 90.]])
    mean, median = predictive(x, curves, scale, prior)
    for i, row in enumerate(x):
        mass = prior * t.pdf(row, df=4, loc=curves[:, [0, 1, 3, 4]], scale=scale[:, None]).prod(1)
        mass /= mass.sum()
        expected = brentq(lambda z: mass@t.cdf(z, df=4, loc=curves[:, 2], scale=scale)-.5, -200, 300)
        np.testing.assert_allclose([mean[i], median[i]], [mass@curves[:, 2], expected], rtol=0, atol=1e-8)


def test_screen_order_equivariance_and_plateaus():
    bank = templates(6)
    assert bank.shape == (3, 64, 5)
    assert np.all(np.diff(bank, axis=-1) <= 0) and np.all(np.diff(bank[-1]) == 0)
    x = np.array([[100., 85., 40., 30.], [77., 82., 79., 61.], [98., 97., 95., 94.]])
    first, weights = bayes(x, power=6)
    reverse, w = bayes(x[::-1], power=6)
    for k in first:
        np.testing.assert_allclose(first[k], reverse[k][::-1], atol=1e-9, rtol=0)
    for k in weights:
        np.testing.assert_allclose(weights[k], w[k], atol=1e-14)
        np.testing.assert_allclose(weights[k].sum(), 1.)
    assert len(first)==6 and 'diagonal_response' in first


def test_interpolation_on_affine_profiles_and_sigmoid():
    x = np.array([60.-10*T, 50.-6*T, 100*expit(.5-1.6*T)])
    got = interpolate(x)
    for k in ('midpoint', 'four_mean', 'central_mean', 'cubic', 'natural', 'pchip',
              'akima', 'isotonic', 'quadratic'):
        np.testing.assert_allclose(got[k][:2], [60., 50.], atol=1e-11)
    assert abs(got['hill'][-1] - 100*expit(.5)) < 1e-6
    swapped = interpolate(x[:, ::-1])
    for k in ('cubic', 'natural', 'pchip', 'akima', 'quadratic'):
        np.testing.assert_allclose(got[k], swapped[k], atol=1e-11)


def test_supervised_baselines_do_not_use_query_targets():
    rng = np.random.default_rng(357)
    x = rng.uniform(0., 100., size=(54, 4))
    q = x[:9].copy()
    y = np.full(len(x), 55.)
    got = learned(x, y, q)
    assert len(got)==12
    for name,p in got.items():
        assert p.shape == (len(q),)
        if name.endswith('_raw'):
            np.testing.assert_allclose(p, 55., atol=1e-8)


def test_asymptotic_plateau_converges():
    q = np.array([[100., 100., 100., 66.], [98.38, 100., 100., 65.55]])
    estimates = interpolate(q)['hill']
    assert np.all((estimates > 99.) & (estimates <= 100.))
