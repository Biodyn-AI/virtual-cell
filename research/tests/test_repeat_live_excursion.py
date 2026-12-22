"""Small synthetic cases for the two-hour excursion forecast."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logit
from scripts.repeat_live_excursion import METHODS, cues, fit, forecasts, products, rotate


def observations():
    rng = np.random.default_rng(42)
    size = 240
    x = rng.normal(size=(size, 30))
    x[:, 0] = np.repeat(np.arange(24, 48, 2), 20)
    x[:, 21:23] = -abs(x[:, 21:23])
    x[:, 23:28] = abs(x[:, 23:28])
    probs = rng.uniform(.002, .3, (size, 10))
    return x, probs, np.arange(size) % 4, rng.permutation(size), rng.random(120) < .15


def test_new_low_uses_previous_minimum_even_with_ties():
    x = np.zeros((5, 30))
    past = np.array([4., 1., 2., 3.])
    now = np.array([-1., 1., 1.5, 4., 6.])
    x[:, 21] = now - np.maximum(now, past.max())
    x[:, 22] = -.12
    x[:, 17] = now - past[0]
    x[:, 23:25] = [.15, .05]
    x[:, 26:28] = [np.ptp(past), .12]
    a, s, v = cues(x).T
    np.testing.assert_allclose(a, np.log1p(np.maximum(past.min()-now, 0.)/3.05))
    np.testing.assert_array_equal(s, 0.)
    np.testing.assert_allclose(v, np.log(2.))
    np.testing.assert_allclose(cues(x, 'peak')[:, 0], np.log1p(-x[:, 21]/3.05))
    np.testing.assert_allclose(cues(x, 'step')[:, 0], np.log1p(np.maximum(0., -x[:, 17])/3.05))


def test_products_exclude_squares_and_allow_one_column():
    x = np.array([[2., 3., 5., 7.]])
    np.testing.assert_array_equal(products(x), [[2, 3, 5, 7, 6, 10, 14, 15, 21, 35]])
    np.testing.assert_array_equal(products(x[:, :1]), [[2]])


def test_rotation_respects_image_and_original_order():
    z = np.arange(15).reshape(5, 3)
    r = rotate(z, np.array([1, 2, 1, 1, 1]), np.array([24, 24, 24, 26, 24]),
               np.array([4, 3, 0, 2, 1]))
    np.testing.assert_array_equal(r, z[[4, 1, 0, 3, 2]])


def test_offset_fit_matches_independent_minimum():
    x, z, f, _, y = observations()
    n = len(y)
    f[:30] = 4
    m = x[:, 1:5]
    b = z[:, 1]
    pred, info = fit(m, b, f[:n], y, 16.)
    w = np.array([n/(5*(f[:n] == i).sum()) for i in f[:n]])
    mean = w @ m[:n] / n
    sd = np.sqrt(w @ (m[:n]-mean)**2/n)
    design = np.c_[np.ones(len(m)), np.clip((m-mean)/sd, -4., 4.)]
    def objective(c):
        score = logit(b[:n])+design[:n]@c
        return np.sum(w*(np.logaddexp(0., score)-y*score))+8*(c@c)
    other = minimize(objective, np.zeros(5), method='BFGS', tol=1.e-9)
    np.testing.assert_allclose(info['coefficients'], other.x, atol=2.e-6)
    expect = expit(logit(b[n:])+np.clip(design[n:]@other.x, -np.log(16), np.log(16)))
    np.testing.assert_allclose(pred, expect, atol=2.e-6)


def test_constant_feature_and_degenerate_no_splits():
    x = np.ones((100, 1))
    pred, info = fit(x, np.full(100, 1.), np.zeros(99), np.zeros(99), .001)
    assert info['coefficients'][1] == 0.
    np.testing.assert_allclose(pred, expit(logit(.99999)-np.log(16)))


def test_all_arms_and_projection_constraints():
    x, z, f, ix, y = observations()
    p, info = forecasts(x, z, f, ix, y)
    assert p.shape == (120, 14) and len(set(METHODS)) == 14 and METHODS[-1] == 'excursion_joint'
    assert np.min(p) >= 0 and np.max(p) <= 1
    assert len(info) == 12
    u, r, a, t = z[len(y):, [0, 1, 4, 9]].T
    b = (32*a+y.sum()*expit(logit((a+t)/2)+.5*(logit(r)-logit(u))))/(32+y.sum())
    for i in range(4):
        for h in range(36, 48, 2):
            pick = (f[len(y):] == i) & (x[len(y):, 0] == h)
            summed = p[pick, METHODS.index('excursion_sum')]
            limited = p[pick, METHODS.index('excursion_budget')]
            assert abs(summed.sum()-b[pick].sum()) < 1.e-13
            assert np.linalg.norm(limited) <= np.linalg.norm(b[pick])+1.e-14
            np.testing.assert_allclose(limited/limited[0], p[pick,-1]/p[pick,-1][0])


def test_later_times_and_permutation_have_no_effect():
    x, z, f, ix, y = observations()
    p, _ = forecasts(x, z, f, ix, y)
    order = np.r_[np.arange(120), np.arange(239, 119, -1)]
    permuted, _ = forecasts(x[order], z[order], f[order], ix[order], y)
    np.testing.assert_allclose(permuted[::-1], p, atol=1.e-13, rtol=0.)
    x[-20:, 1:] *= 100
    z[-20:] = .99
    changed, _ = forecasts(x, z, f, ix, y)
    np.testing.assert_array_equal(changed[:-20], p[:-20])


def test_refuse_later_windows_repeated_rows_and_late_labels():
    x, z, f, ix, y = observations()
    with pytest.raises(ValueError):
        forecasts(x, z, f, ix, np.r_[y, 0])
    with pytest.raises(ValueError):
        forecasts(x, z, f, ix*0, y)
    with pytest.raises(ValueError):
        forecasts(x, z, f, ix, y.astype(int)+2)
    x[-1, 0] = 48
    with pytest.raises(ValueError):
        forecasts(x, z, f, ix, y)
