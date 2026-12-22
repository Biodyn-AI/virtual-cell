"""Exact endpoint enumeration checks heterogeneous means, null size and the worst-case endpoint probability."""

from itertools import product
import numpy as np
from repeat_conditional_mean import bounds, extreme_null


def test_full_heterogeneous_null_enumeration():
    a = np.array([0.5, 1.5, 3.0])
    alpha = 0.25
    for p in product([0, 0.25, 0.5, 0.75, 1.0], repeat=3):
        p = np.array(p)
        mean = float(np.mean(a * (2 * p - 1)))
        rejection = 0.0
        expectation = 0.0
        for outcome in product([0, 1], repeat=3):
            use = np.array(outcome, dtype=bool)
            mass = float(np.prod(np.where(use, p, 1 - p)))
            y = np.where(use, a, -a)
            r = bounds(a, y, alpha)
            expectation += mass * r["e_zero"]
            if r["lower"] > mean + 1e-12:
                rejection += mass
        assert rejection <= alpha + 1e-12
        if mean <= 0:
            assert expectation <= 1.0 + 1e-12


def test_optimal_composite_null_witness():
    a = np.array([0, 0.5, 1.0, 2.0, 4.0])
    pstar, probs = extreme_null(a)
    w = a[a > 0]
    assert abs(np.sum(w * (2 * probs - 1))) < 1e-10
    for p in product(np.linspace(0, 1, 7), repeat=4):
        if w @ (2 * np.array(p) - 1) <= 0:
            assert np.prod(p) <= pstar + 1e-12
    np.testing.assert_allclose(extreme_null(np.ones(18))[0], 2.0**-18)
    assert bounds(np.zeros(3), np.zeros(3), 0.05)["lower"] == 0


def test_zero_factor_and_ideal_ceiling():
    a = np.array([1.0, 2.0, 2.0])
    assert bounds(a, [0.5, 2.0, -2.0], 0.05)["lower"] == -np.mean(a)
    ideal = bounds(a, a, 0.65)["lower"]
    for row in product([-0.9, 0.2, 1.0], repeat=3):
        assert bounds(a, a * np.array(row), 0.65)["lower"] <= ideal + 1e-12
