import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from scripts.repeat_viability_order import smooth


def naive(mono, values):
    """Use one independent three-point regression for every parallel dose line."""
    estimates = []
    for order in [(0, 1), (1, 0)]:
        current = values.copy()
        for axis in order:
            for i, curves in enumerate(mono):
                x = curves[axis]
                weight = max(x[0]-x[-1], 0)/(10 + abs(x[0]-x[1]) + abs(x[1]-x[2]))
                for j in range(3):
                    line = current[i, :, j] if axis == 0 else current[i, j]
                    line += weight * (isotonic_regression(line, increasing=False).x-line)
        estimates.append(current)
    return np.mean(estimates, axis=0)


def test_adaptation_and_axis_symmetry():
    rng = np.random.default_rng(317)
    mono = rng.normal(70, 30, (37, 2, 3))
    values = rng.normal(70, 20, (37, 3, 3))
    original = values.copy()
    actual = smooth(mono, values)
    np.testing.assert_allclose(actual, naive(mono, values), atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(values, original)
    for mode in ('adaptive', 'full', 'reverse'):
        swapped = smooth(mono[:, ::-1], values.transpose(0, 2, 1), mode)
        np.testing.assert_array_equal(smooth(mono, values, mode), swapped.transpose(0, 2, 1))
    full = smooth(mono, values, 'full')
    assert all(np.diff(full, axis=k).max() < 1e-12 for k in [1, 2])


def test_nonfalling_single_curves_leave_grid_unchanged():
    mono = np.array([[[1., 2., 3.], [3., 1., 3.]]])
    values = np.arange(9.).reshape(1, 3, 3)
    np.testing.assert_array_equal(smooth(mono, values), values)
    np.testing.assert_allclose(smooth(mono, values, 'reverse'), 4.)
    with pytest.raises(ValueError):
        smooth(mono, values*np.nan)
    with pytest.raises(ValueError):
        smooth(mono, values, 'unrecognized')
