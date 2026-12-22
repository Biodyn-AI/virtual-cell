import numpy as np
import pytest

from scripts import repeat_pattern_target as target


def test_thresholds_use_reference_lower_median_and_nearest_grid_with_lower_ties():
    y = np.tile([0, 1, 2, 20, 50, 9000], (128, 1))
    y[64:] *= 2
    expected = [target.GRID[:-1][np.argmin(np.abs(target.GRID[:-1]-v))] for v in y[0]]
    np.testing.assert_array_equal(target.thresholds(y), expected)
    with pytest.raises(ValueError):
        target.thresholds(y[:16])
    np.testing.assert_array_equal(target.codes(target.BITS.astype(int), np.zeros(6, int)), np.arange(64))


def test_joint_probability_masses_are_consistent():
    p = np.random.default_rng(42).random((300, 6))
    law = target.product(p)
    np.testing.assert_allclose(law @ target.BITS, p, atol=1e-14)
    np.testing.assert_array_equal(target.product(target.BITS), np.eye(64))
    np.testing.assert_allclose(target.normalize(2 * law), law, atol=1e-14)
    for invalid in [np.ones((2, 63)), np.zeros((2, 64)), -law, law*np.nan]:
        with pytest.raises(ValueError):
            target.normalize(invalid)


def test_distribution_conversion_preserves_probability_direction():
    rng = np.random.default_rng(25)
    y = rng.integers(30, size=(128, 6))
    cdf = np.sort(rng.random((8, 6, 64)), axis=2)
    cut = target.thresholds(y)
    law = target.from_cdf(cdf, cut)
    col = np.searchsorted(target.GRID, cut)
    np.testing.assert_allclose(law @ target.BITS, 1 - cdf[:, np.arange(6), col], atol=1e-14)
