"""Small, direct alternatives to the study 537 implementations."""
from itertools import combinations

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import rankdata

from scripts import repeat_five_matched as matched


def test_all_pair_gradient():
    rng = np.random.default_rng(42)
    x, z = rng.normal(size=(3, 5, 3)), rng.normal(size=(3, 5, 2))
    b = rng.normal(size=(3, 2))
    loss, grad = matched.objective(b.ravel(), x, z)
    pairs = [np.outer(u[i] - u[j], v[i] - v[j])
             for u, v in zip(x, z, strict=True) for i, j in combinations(range(5), 2)]
    scores = np.sum(pairs * b, axis=(1, 2))
    np.testing.assert_allclose(loss, np.logaddexp(0., -scores).mean() + .0175 * np.sum(b*b))
    direct = -(expit(-scores)[:, None, None] * pairs).mean(0) + .035*b
    np.testing.assert_allclose(grad, direct.ravel(), atol=1e-14)
    shifted = matched.objective(b.ravel(), x + 3, z - 7)
    np.testing.assert_allclose(shifted[1], grad, atol=1e-13)
    # Verify a central difference independently of either gradient implementation.
    plus = matched.objective(b.ravel()+1e-5, x, z)[0]
    minus = matched.objective(b.ravel()-1e-5, x, z)[0]
    assert (plus-minus)/2e-5 == pytest.approx(sum(grad), abs=1e-8)


def test_ties_and_overflow():
    y = np.array([[0, 0, 4, 8000, 8000], [1, 1, 1, 1, 1]])
    z, grid = matched.outcome_features(y)
    assert grid.shape == (2, 65, 7)
    assert np.isfinite(grid).all()
    np.testing.assert_allclose(z.mean(1), 0., atol=1e-15)
    np.testing.assert_allclose(z[..., 3], (rankdata(y, axis=1)-3) * np.sqrt(12)/5, atol=1e-15)
    np.testing.assert_allclose(grid[0, -1], z[0, -1])
    np.testing.assert_allclose(z[1], 0.)
    assert grid[0, 0, 0] - grid[0, 1, 0] == 1.


def test_balancing_handles_sparse_marginals_and_preserves_odds():
    kernel = np.array([[[4., 1., 3.], [1., 8., 1.], [1., 8., 1.]]])
    mass = np.array([[.25, .75, 0.]])
    fitted = matched.balance(kernel, mass)
    np.testing.assert_allclose(fitted.sum(-1), 1., atol=1e-11)
    np.testing.assert_allclose(fitted.mean(1), mass, atol=1e-11)
    a, b, c = fitted[0]
    np.testing.assert_array_equal(b, c)
    assert a[2] == b[2] == c[2] == 0.
    assert (a[0]*b[1])/(a[1]*b[0]) == pytest.approx(32.)
    np.testing.assert_allclose(matched.balance(kernel[:, ::-1], mass), fitted[:, ::-1])
    np.testing.assert_array_equal(matched.balance(kernel, np.array([[0., 0., 1.]]))[0],
                                  np.tile([0., 0., 1.], (3, 1)))
    with pytest.raises(ValueError):
        matched.balance(kernel, mass*2)


def test_disjoint_screen_and_balanced_controls():
    rng = np.random.default_rng(537)
    x = rng.poisson(1.3, (2, 128, 5))
    y = rng.poisson(1.4, (2, 128, 6))
    idx = np.array([rng.permutation(128)[:32] for _ in x])
    x[np.arange(2)[:, None], idx[:, :2]] = 2
    inputs = np.stack([matched.visible(xi, xi[:7]) for xi in x])
    assert inputs.shape == (2, 128, 30)
    train, query, paired = matched.split_inputs(inputs, y, idx)
    assert train.shape == (2, 96, 30) and paired.shape == (2, 96, 6)
    for i in range(len(x)):
        np.testing.assert_array_equal(paired[i], np.delete(y[i], idx[i], axis=0))
        np.testing.assert_array_equal(query[i], inputs[i, idx[i]])
    broken = y.astype(float)
    broken[np.arange(2)[:, None], idx] = np.nan
    for actual, expected in zip(matched.split_inputs(inputs, broken, idx),
                                (train, query, paired), strict=True):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        matched.split_inputs(inputs, y, idx * 0)

    margins = np.sort(rng.random((2, 19, 6, 64)), axis=-1)
    rates, diagnostics = matched.predict(train, query, paired, margins, trees=2, updates=2)
    assert rates.shape == (2, 16, 32, 6, 64)
    assert np.isfinite(rates).all() and rates.min() >= 0 and rates.max() <= 1
    assert np.diff(rates, axis=-1).min() >= -1e-12
    assert diagnostics['gradient'] < 1e-5
    assert diagnostics['balance'] < 1e-10
    for name in matched.SAME:
        if name != 'control_joint':
            rate = rates[:, matched.NEW.index(name)]
            np.testing.assert_allclose(rate.mean(1), margins[:, -1], atol=1e-10)
    np.testing.assert_allclose(rates[:, :, 0], rates[:, :, 1], atol=1e-7)
    with pytest.raises(ValueError):
        matched.predict(train, query, y, margins)


def test_centered_and_total():
    rng = np.random.default_rng(55)
    y = rng.integers(10, size=(32, 6))
    p = np.sort(rng.random((4, 32, 6, 64)), axis=-1)
    total, centered = matched.products(p, y)
    assert total.shape == centered.shape == (6, 4, 4)
    for a, b in combinations(range(4), 2):
        f = .25*p[a]+.75*p[b]
        error = f - (y[:, :, None] <= matched.GRID[:-1])
        for matrix, e in [(total, error), (centered, error-error.mean(0))]:
            pair = (.0625*matrix[:, a, a] + .5625*matrix[:, b, b] + .375*matrix[:, a, b])
            expected = (e**2 @ matched.WIDTHS).mean(0)
            np.testing.assert_allclose(pair, expected, atol=1e-13)
