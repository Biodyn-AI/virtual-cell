"""Verify the worst-site bounds independently from the returned feasible weights."""

import numpy as np
import pytest

from scripts.repeat_percentile_frontier import frontier


def _check(gram, baseline, by_marker):
    estimate = frontier(gram, baseline, by_marker=by_marker)
    weights, dual = estimate["weights"], estimate["dual"]
    assert weights.shape == (6, gram.shape[-1]) and dual.shape == (len(gram),)
    for array in (weights, dual):
        assert array.min() >= 0
        np.testing.assert_allclose(array.sum(-1), 1., atol=1e-13, rtol=0.)
    if not by_marker:
        np.testing.assert_array_equal(weights, np.tile(weights[0], (6, 1)))
    ratios = np.array([np.mean([w @ q @ w for w, q in zip(weights, matrices)]) / base
                       for matrices, base in zip(gram, baseline)])
    np.testing.assert_allclose(estimate["ratios"], ratios, atol=1e-13)
    # For a quadratic form the intercept at the tangent is minus its value.
    slopes = sum(prob * np.stack([q @ w for q, w in zip(matrices, weights)]) / (3*base)
                 for prob, matrices, base in zip(dual, gram, baseline))
    if not by_marker:
        slopes = slopes.sum(axis=0, keepdims=True)
    lower = slopes.min(axis=1).sum() - dual @ ratios
    assert estimate["lower"] == pytest.approx(lower, abs=1e-11)
    assert estimate["upper"] == pytest.approx(max(ratios), abs=1e-12)
    assert -1e-12 <= estimate["upper"] - estimate["lower"] < 1e-7
    return estimate


@pytest.mark.parametrize("by_marker", [False, True])
def test_two_sites_balance_their_ratios_not_raw_errors(by_marker):
    # min max(w^2, 4*(1-w)^2, 0) has optimum w=2/3 and site masses (2/3,1/3,0).
    gram = np.repeat(np.array([np.diag([2., 0]), np.diag([0., 1]), np.zeros((2, 2))])
                     [:, None], 6, axis=1)
    fit = _check(gram, np.array([2., .25, 1.]), by_marker)
    np.testing.assert_allclose(fit["weights"][:, 0], 2/3, atol=1e-6)
    np.testing.assert_allclose(fit["dual"], [2/3, 1/3, 0.], atol=1e-6)
    assert fit["upper"] == pytest.approx(4/9, abs=1e-9)


def test_duplicate_methods_and_marker_specific_boundaries():
    # The first three markers favor method A, the others favor identical B and C.
    residual = np.array([[0., 1., 1.]]*3 + [[1., 0., 0.]]*3)
    gram = (residual[:, None, :] * residual[:, :, None])[None]
    pooled = _check(gram, np.ones(1), False)
    separate = _check(gram, np.ones(1), True)
    assert pooled["upper"] == pytest.approx(.25)
    assert separate["upper"] < 1e-12


def test_one_method_and_all_methods_equal():
    for n in (1, 4):
        gram = np.full((2, 6, n, n), .05)
        fit = _check(gram, np.array([.05, .1]), True)
        np.testing.assert_allclose(fit["ratios"], [1., .5])


def test_nearly_collinear_six_site_gram():
    rng = np.random.default_rng(551)
    common = np.sqrt(.06) * rng.normal(size=(6, 6, 100, 1))
    residuals = common + rng.normal(size=(6, 6, 100, 28))*.014
    residuals[..., -1] = residuals[..., 0]
    gram = residuals.swapaxes(-1, -2) @ residuals / 100
    baseline = gram[:, :, 0, 0].mean(1)
    pooled = _check(gram, baseline, False)
    separate = _check(gram, baseline, True)
    assert separate["upper"] <= pooled["upper"] + 1e-9 <= 1 + 1e-8


def test_reject_invalid_gram_or_baseline():
    gram = np.ones((1, 6, 2, 2))
    for bad in ([0], [-1], [1, 1], [np.nan]):
        with pytest.raises(ValueError):
            frontier(gram, bad)
    for bad in (gram[:, :5], gram[..., 0], gram[:, :, :1], gram*np.inf,
                gram + np.array([[0, 1], [0, 0]]), gram - np.eye(2)):
        with pytest.raises(ValueError):
            frontier(bad, [1.])
