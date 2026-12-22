import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_two_times import (
    moment_bounds,
    project_moments,
    three_hour_columns,
)


def test_sharp_physical_bounds_match_an_independent_discrete_moment_problem():
    x = np.arange(501) / 500
    p = np.array([0.15, 0.42, 0.43])
    rates = np.array([0.12, 0.54, 0.91])
    a, b = p @ rates, p @ (rates**2)
    lo, hi = moment_bounds(np.array([a]), np.array([b]))
    eq = np.vstack((np.ones(len(x)), x, x**2))
    minv = linprog(x**8, A_eq=eq, b_eq=[1, a, b]).fun
    maxv = -linprog(-(x**8), A_eq=eq, b_eq=[1, a, b]).fun
    np.testing.assert_allclose([lo[0], hi[0]], [minv, maxv], atol=2e-5)
    lower, upper = moment_bounds(
        np.array([0.0, 1.0, 0.75]), np.array([0.0, 1.0, 0.75**2])
    )
    np.testing.assert_allclose(lower, [0, 1, 0.75**8])
    np.testing.assert_allclose(upper, lower)


def test_projection_handles_clock_reversal_and_fast_apparent_clearance():
    a, b = project_moments(np.array([0.6, 0.6, 0.7]), np.array([0.8, 0.1, 0.6]))
    np.testing.assert_allclose([a[0], b[0]], [0.7, 0.7])
    assert np.isclose(b[1], a[1] ** 2)
    assert np.isclose(a[1] - 0.6 + 2 * a[1] * (b[1] - 0.1), 0)
    assert 0.7 == a[2] and 0.6 == b[2]


def test_nagoya_three_hour_reader_cannot_admit_later_sample_columns():
    header = [
        f"data_{a}_{h}h_{r}.raw"
        for a in ("WT", "KO")
        for h in (0, 3, 6, 12, 24, 48)
        for r in range(1, 4)
    ]
    cols = three_hour_columns(header)
    assert len(cols) == 6 and all("_3h_" in k for k in cols)
