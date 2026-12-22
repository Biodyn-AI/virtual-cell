import numpy as np
import pytest

from scripts.repeat_percentile_affine import weights
from scripts.repeat_percentile_interactions import design, fit, products, predict, SELECTED


def example():
    rng = np.random.default_rng(42)
    return rng.uniform(.2, .8, (84, 37, 6)), rng.uniform(.1, .9, (37, 6))


def test_block_solver_matches_constrained_least_squares():
    p, y = example()
    x = design(p)
    g = products(p, y)
    coef = fit(g)
    n = len(SELECTED)
    assert x.shape == (37*6, 5*n)
    scale = np.sqrt(np.r_[np.full(n, 1.e-6), np.full(4*n, 1.e-4)])
    augmented = np.vstack([x/np.sqrt(y.size), np.diag(scale)])
    response = np.r_[y.ravel()/np.sqrt(y.size), np.zeros(len(coef))]
    reduced = augmented[:, 1:].copy()
    reduced[:, :n-1] -= augmented[:, [0]]
    rest = np.linalg.lstsq(reduced, response-augmented[:, 0], rcond=None)[0]
    np.testing.assert_allclose(coef, np.r_[1-rest[:n-1].sum(), rest], atol=2.e-8, rtol=0.)


def test_removing_interactions_recovers_the_signed_control():
    p, y = example()
    g = products(p, y)
    subset = p[SELECTED]
    a = (subset-y).reshape(len(subset), -1)
    old = weights(a @ a.T/y.size, subset, 0, penalty=1.e-6, anchor=0.)
    new = fit(g, interactions=False)
    np.testing.assert_allclose(new[:len(old)], old, atol=1e-9, rtol=0.)
    assert not new[len(old):].any()


def test_visibility_order_and_centering():
    p, y = example()
    x = design(p)
    np.testing.assert_allclose(x[:, len(SELECTED):].reshape(37, 6, -1).mean(0), 0., atol=1.e-12)
    model = fit(products(p, y))
    forecast = predict(p, model)
    np.testing.assert_allclose(predict(p[:, ::-1], model), forecast[::-1], atol=1.e-11, rtol=0.)
    assert forecast.shape == y.shape and 0 <= forecast.min() <= forecast.max() <= 1
    with pytest.raises(ValueError):
        design(p[:-1])
    with pytest.raises(ValueError):
        products(p, y[:-1])
    with pytest.raises(ValueError):
        fit(products(p, y), penalty=0.)
