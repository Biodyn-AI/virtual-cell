"""Numerical and masking checks for the nested historical count diagnostic."""
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_five_discrepancy as study
from scripts.repeat_five_smooth import split
from scripts.repeat_surface_score import WIDTHS


def test_exclude_two_blocks_simultaneously():
    rng = np.random.default_rng(540)
    order = split(3)
    x = rng.normal(size=(3, 128, 30))
    y = rng.integers(10, size=(3, 128, 6))
    for i, j in combinations(range(4), 2):
        train, visible, paired = study.reduced(x, y, order, i, j)
        hidden = np.concatenate((order[i], order[j]), axis=1)
        masked = y.astype(float)
        for k, held in enumerate(hidden):
            np.testing.assert_array_equal(train[k], np.delete(x[k], held, axis=0))
            np.testing.assert_array_equal(visible[k], x[k, held])
            np.testing.assert_array_equal(paired[k], np.delete(y[k], held, axis=0))
            masked[k, held] = np.nan
        np.testing.assert_array_equal(paired, study.reduced(x, masked, order, i, j)[2])
    with pytest.raises(ValueError):
        study.reduced(x, y, order, 1, 1)
    with pytest.raises(ValueError):
        study.reduced(x, y, order*0, 0, 1)


def test_inner_fit_input_contract_and_tied_queries():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 64, 30))
    y = rng.integers(1, 10, size=(2, 64, 6))
    query = np.concatenate([x[:, :32], x[:, :32]], axis=1)
    p = study.inner(x, query, y, trees=2, updates=2)
    assert p.shape == (2, 2, 2, 32, 6, 64)
    np.testing.assert_allclose(p[:, 0], p[:, 1], atol=1e-8)
    assert np.min(p) >= 0 and np.max(p) <= 1 and np.diff(p, axis=-1).min() >= -1e-14
    with pytest.raises(ValueError):
        study.inner(x, query, np.concatenate([y, y], axis=1))


def test_columns_and_degenerate_cases():
    rng = np.random.default_rng(42)
    a, b = np.sort(rng.random((2, 32, 6, 64)), axis=-1)
    average = (a+b)/2
    rms = np.array([np.sqrt(np.mean((d**2)@WIDTHS)/WIDTHS.sum()) for d in a-b])
    u = np.clip((rms-rms.mean())/rms.std(), -2., 2.)
    r = average-average.mean(0)
    d = (a-b)/2
    s = average*(1-average)*(2*average-1)
    for shuffle in (True, False):
        v = u[np.random.default_rng(540).permutation(32)] if shuffle else u
        direct = np.stack((r, d, s, r*v[:, None, None], d*v[:, None, None]), axis=-1)
        direct -= direct.mean(0)
        np.testing.assert_allclose(study.columns(a, b, shuffle), direct, atol=1e-13)
    zero = np.zeros_like(a)
    np.testing.assert_array_equal(study.columns(zero, zero), 0.)


def test_solution_against_weighted_stacked_least_squares():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(6, 25, 5))
    y = rng.normal(size=(6, 25))
    gram = x.transpose(0, 2, 1)@x/25
    rhs = np.einsum('mnd,mn->md', x, y)/25
    coef, gap = study.solve(gram, rhs, False)
    assert gap < 1e-9
    design = np.zeros((150, 35))
    for i in range(6):
        sl = slice(i*25, (i+1)*25)
        design[sl, :5] = x[i]
        design[sl, 5+i*5:10+i*5] = x[i]
    moments = (x*x).mean(1)
    penalties = np.r_[.6*moments.mean(0), moments.ravel()]*25
    full = np.vstack((design, np.diag(np.sqrt(penalties))))
    optimum = np.linalg.lstsq(full, np.r_[y.ravel(), np.zeros(35)], rcond=None)[0].reshape(7, 5)
    np.testing.assert_allclose(coef, optimum[0]+optimum[1:], atol=1e-12)
    z = np.zeros_like
    constant, _ = study.solve(z(gram), z(rhs), False)
    np.testing.assert_array_equal(constant, 0.)


def test_nested_regression_and_all_controls():
    rng = np.random.default_rng(5)
    pair = np.sort(rng.random((2, 3, 2, 32, 6, 64)), axis=-1)
    y = rng.integers(10, size=(2, 3, 32, 6))
    coef, gap = study.fit(pair, y)
    assert gap < 1e-9 and coef.shape == (6, 6, 5)
    np.testing.assert_array_equal(coef[1, :, 3:], 0.)
    np.testing.assert_array_equal(coef[3, :, [0, 2, 3, 4]], 0.)
    np.testing.assert_array_equal(coef[4, :, 2], 0.)
    np.testing.assert_array_equal(coef[0], np.tile(coef[0, :1], (6, 1)))
    np.testing.assert_allclose(study.fit(pair[:, ::-1], y[:, ::-1])[0], coef, atol=1e-10)
    anchor = np.sort(rng.random((2, 6, 64)), axis=-1)
    pred, checks = study.predict(pair[:, 0], coef, anchor)
    assert pred.shape == (2, 9, 32, 6, 64)
    np.testing.assert_allclose(pred[:, 0], pair[:, 0].mean(1))
    np.testing.assert_allclose(pred[:, -2].mean(1), anchor, atol=1e-10)
    assert min(pred.ravel()) >= 0 and max(pred.ravel()) <= 1
    assert np.diff(pred, axis=-1).min() >= -1e-14 and max(checks.values()) < 1e-9
    with pytest.raises(ValueError):
        study.fit(pair[:, :2], y[:, :2])
    with pytest.raises(ValueError):
        study.fit(pair, np.full_like(y, -1))
