from itertools import permutations

import numpy as np
import pytest

from scripts.repeat_percentile_feasibility import improvement_limits


def test_rearrangement_bounds_and_ties():
    x = np.array([[-.1, .9], [.25, .6], [.75, .2], [1.1, .1]])
    p = np.array([[.125, .875], [.375, .625], [.625, .325], [.875, .175]])
    # Construct a supporting normal for the second column, then perturb x along it.
    x[:, 1] = p[:, 1] + np.array([.25, .1, -.1, -.1])
    lower, upper = improvement_limits(x, p)
    targets = np.array(list(permutations((np.arange(4)+.5)/4)))[:, :, None]
    gains = ((x-targets)**2 - (p-targets)**2).mean(axis=1)
    np.testing.assert_allclose(lower, gains.min(axis=0))
    np.testing.assert_allclose(upper, gains.max(axis=0))
    tied = (targets[0]+targets[1])/2
    assert np.all(((x-tied)**2-(p-tied)**2).mean(axis=0) >= lower-1.e-14)


def test_require_same_cells_and_markers():
    with pytest.raises(ValueError):
        improvement_limits(np.zeros((2, 1)), np.zeros((1, 2)))
