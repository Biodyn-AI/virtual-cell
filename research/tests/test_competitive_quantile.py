import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from competitive_quantile import fit_slopes, weighted_slope


def test_zero_slope_prior_shrinks_sparse_evidence_and_bounds_influence():
    x = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0], [4.0, 100.0]])
    assert np.allclose(weighted_slope(x, y, 0.15), [2.0, 0.0])


def test_lad_fits_two_directions_with_missing_direct_readouts():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(150, 6))
    b = rng.normal(size=(150, 1))
    truth = 4.0 + 2.0 * x - 0.75 * b
    truth[0, 2] = np.nan
    intercept, signed, common = fit_slopes(truth, x, b, 'both', 0.05)
    assert np.max(np.abs(intercept - 4.0)) < 0.02
    assert np.max(np.abs(signed - 2.0)) < 0.02
    assert np.max(np.abs(common + 0.75)) < 0.02
