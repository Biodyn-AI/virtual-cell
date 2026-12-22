import numpy as np
import pytest

from repeat_erk_poststim import issue_features, native_minutes
from repeat_erk_poststim_fit import adaptation, persistence_weight


def test_native_post_stimulation_clock_requires_an_observed_frame():
    assert native_minutes(4, 15, [15, 30, 45, 90]) == [5, 6, 7, 10]
    with pytest.raises(ValueError, match="native frame"):
        native_minutes(4, 12, [15])


def test_issue_features_do_not_require_same_cell_at_earlier_times():
    first = np.array([4.0, 8.0, np.nan])
    middle = np.array([2.0, np.nan])
    current = np.array([2.0, 4.0, np.nan, -1.0, 8.0])
    rows, x = issue_features(first, middle, current, "EGF", 2, 1)
    assert rows.tolist() == [0, 1, 4]
    assert np.allclose(x[:, :5], [[1, 2.5, 1, 2, 1], [2, 2.5, 1, 2, 1], [3, 2.5, 1, 2, 1]])
    assert np.allclose(x[:, 5:], [[1, 0, np.log1p(2), 1, np.log(2), 1]] * 3)


def test_damped_field_extrapolation_is_bounded_and_resets_after_reversal():
    x = np.zeros((3, 11))
    x[:, 1:5] = [[0, 1, 1.5, 3], [0, 1, 0.9, 3], [0, 1, 3, 0.25]]
    got = adaptation(x)
    assert np.isclose(got[0], 0.5 * (0.5 + 0.5**2 + 0.5**3))
    assert got[1] == 0
    assert got[2] == 0.25
    assert persistence_weight(np.array([1.0, 2.0]), np.array([0.5, 1.0]), np.ones(2)) == 0.5
