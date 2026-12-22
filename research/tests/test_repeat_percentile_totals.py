"""Verify exact-total conditioning with exhaustive and seeded profile assignments."""

from itertools import permutations, product

import numpy as np
import pytest

from scripts.repeat_percentile_totals import conditional


def test_conditional_controls_with_interleaved_totals():
    x = np.zeros((6, 6), int)
    x.flat[::7] = [3, 1, 3, 2, 1, 3]
    groups = [[1, 4], [3], [0, 2, 5]]
    rng = np.random.default_rng(108)
    y = (rng.random(x.shape).argsort(0) + .5)/len(x)
    pred = rng.random(x.shape)
    actual = conditional(x, y, pred, np.random.default_rng(33), 37)
    assert set(actual) == {"groups", "eligible", "observed", "expected", "shuffled",
                           "within_gain", "between_gain"}
    assert actual["groups"] == 3 and actual["eligible"] == 5
    observed = ((pred-y)**2).mean(0)
    np.testing.assert_allclose(actual["observed"], observed)
    every = []
    for assignments in product(*(permutations(g) for g in groups)):
        reassigned = pred.copy()
        for g, assignment in zip(groups, assignments):
            reassigned[g] = pred[list(assignment)]
        every.append(((reassigned-y)**2).mean(0))
    np.testing.assert_allclose(actual["expected"], np.mean(every, axis=0))

    # Directly move all six scores together, going from smaller to larger totals.
    rng = np.random.default_rng(33)
    profiles = np.tile(pred, (37, 1, 1))
    for group in groups:
        for draw in profiles:
            draw[group] = rng.permutation(pred[group])
    np.testing.assert_allclose(actual["shuffled"], ((profiles-y)**2).mean((1, 2)))
    within = sum(len(g)*(y[g].var(0) - (y[g]-pred[g]).var(0)) for g in groups)/len(x)
    between = sum(len(g)*((y[g].mean(0)-.5)**2 - (y[g]-pred[g]).mean(0)**2)
                  for g in groups)/len(x)
    np.testing.assert_allclose(actual["within_gain"], within, atol=1e-14)
    np.testing.assert_allclose(actual["between_gain"], between, atol=1e-14)
    np.testing.assert_allclose(actual["within_gain"] + actual["between_gain"],
                               ((y-.5)**2).mean(0) - observed, atol=1e-14)


def test_singletons_unchanged_including_unsigned_totals_beyond_uint64():
    x = np.zeros((3, 6), np.uint64)
    x[1, 0] = 1
    x[2, :2] = [2**63, 2**63]
    y = np.arange(18).reshape(x.shape)/18
    out = conditional(x, y, 1-y, np.random.default_rng(0))
    assert out["eligible"] == 0 and out["groups"] == len(x)
    np.testing.assert_array_equal(out["expected"], out["observed"])
    np.testing.assert_array_equal(out["within_gain"], np.zeros(6))
    assert out["shuffled"].shape == (1000,)
    np.testing.assert_allclose(out["shuffled"], out["observed"].mean())


def test_constant_within_group_forecast_cannot_win_within_that_group():
    x = np.zeros((8, 6), int)
    x[:5, 1] = 3
    y = np.repeat((np.arange(8)[:, None]+.5)/8, 6, axis=1)
    pred = np.where(x[:, 1, None] == 3, .3125, .8125) * np.ones_like(y)
    out = conditional(x, y, pred, np.random.default_rng(123))
    assert out["eligible"] == len(x)
    np.testing.assert_allclose(out["shuffled"], out["observed"].mean())
    np.testing.assert_allclose(out["expected"], out["observed"])
    np.testing.assert_array_equal(out["within_gain"], np.zeros(6))
    assert (out["between_gain"] > 0).all()


def test_invalid_inputs():
    x = np.ones((3, 6), int)
    rng = np.random.default_rng(31)
    for bad in (x[:0], x[:, :-1], -x, x.astype(float)):
        with pytest.raises(ValueError):
            conditional(bad, x, x, rng)
    for bad in (x[:-1], 2*x, -x, x*np.nan):
        with pytest.raises(ValueError):
            conditional(x, bad, x, rng)
        with pytest.raises(ValueError):
            conditional(x, x, bad, rng)
    for count in (0, -1, 1.5):
        with pytest.raises(ValueError):
            conditional(x, x, x, rng, count)
