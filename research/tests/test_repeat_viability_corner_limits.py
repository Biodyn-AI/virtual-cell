"""Finite examples of point, omission and empirical-interval feasibility."""
from itertools import product

import numpy as np
import pytest

from scripts import repeat_viability_corner_limits as limits


def test_common_point_impossible_but_positions_can_succeed():
    # The first drug orientation changes which method works at a position.
    error = np.array([[[0., 4.], [4., 0.]], [[0., 4.], [4., 0.]]])
    flat = limits.bound(error, [0, 0], np.eye(2))
    free = limits.bound(error, [0, 1], np.eye(2))
    assert flat['lower'] <= 2. <= flat['upper']
    assert free['lower'] <= 0. <= free['upper']
    assert np.max(abs(free['weights']-np.eye(2))) < 1.e-7


def test_joint_optimum_and_allowance():
    error = np.array([[[0., 4.]], [[2., 0.]]])
    answer = limits.bound(error, [0], np.eye(2))
    assert answer['lower'] <= 4/3 <= answer['upper']
    assert answer['upper']-answer['lower'] < 1.e-7
    relaxed = limits.bound(error, [0], np.eye(2), np.full((2, 1, 2), .4))
    assert relaxed['lower'] <= 4/3-.4 <= relaxed['upper']
    assert relaxed['upper'] < 1. < answer['lower']


def test_failure_budget_is_necessary_but_not_sufficient():
    assert limits.budget(32768) == 410
    rng = np.random.default_rng(42)
    err = rng.normal(size=(4, 3, 5))
    groups = np.array([0, 0, 1])
    W = rng.dirichlet(np.ones(4), size=81)
    best = rng.uniform(.7, 1.3, len(W))
    rows, slack = limits.necessary(err, groups, W, best)
    assert rows.shape == (2, 4) and slack.shape == (2, 2, 5)
    for i, j in product(range(5), repeat=2):
        sample = np.abs(err[:, [0,1,2], [i,i,j]]).mean(1)
        for k, divisor in enumerate((best.mean(), best)):
            excess = (W@sample-best)/divisor
            optimistic = rows[k]@sample - 1. - slack[k,0,i] - slack[k,1,j]
            # With one failure allowed, the worst excess can be removed.
            assert optimistic <= excess.mean()-max(0.,max(excess))/81.+1.e-12
    x = np.array([2.,2.]+[.5]*79)
    rows, slack = limits.necessary(x[:, None, None], [0], np.eye(81), np.ones(81))
    assert np.all(rows@x - slack[:,0,0] < 1.)
    assert np.quantile(1.-x, .0125) < 0.


def test_random_signed_errors_and_direct_grid_search():
    rng = np.random.default_rng(221)
    err = rng.normal(size=(9, 3, 2))
    w = rng.dirichlet(np.ones(9), size=8)
    out = limits.bound(err,[0,0,0],w)
    best = min((w@abs(err@np.array([p,1.-p])).mean(1)).max()
               for p in np.linspace(0.,1.,10001))
    assert -1.e-10 < best-out['lower'] < .0003
    assert out['lower'] <= out['upper'] <= best+1.e-7


def test_reject_incomplete_or_zero_comparisons():
    for bad in (np.array([[np.nan]]),np.array([[-1.]]),np.zeros((1,1))):
        with pytest.raises(ValueError):
            limits.bound(np.ones((1,1,1)),[0],bad)
    with pytest.raises(ValueError):
        limits.necessary(np.ones((1,1,1)),[0],np.ones((2,1)),np.zeros(2))
