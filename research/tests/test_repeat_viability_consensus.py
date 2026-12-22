import numpy as np
import pytest
from scripts.repeat_viability_consensus import consensus


def test_partial_pooling_distinct_plates_and_dose_keys():
    x = np.arange(24, dtype=float).reshape(4, 2, 3)
    line = np.array(['one']*3 + ['two'])
    drug = np.array([['A', 'B'], ['A', 'C'], ['B', 'A'], ['A', 'C']])
    dose = np.full(x.shape, 3.) + np.arange(3)
    dose[2, 0, 1] = 4.1
    expected = x.copy()
    # The first two measurements share a plate. B has two different dose keys.
    expected[0, 0] += 4.5
    expected[1, 0] += 1.5
    expected[2, 1] -= 3.
    plate = np.array(['a', 'a', 'b', 'c'])
    np.testing.assert_array_equal(consensus(x, line, drug, dose, plate), expected)
    # With no plate information, each matrix supplies one vote.
    adjusted = consensus(x, line, drug, dose, np.array(['']*4))
    np.testing.assert_array_equal(adjusted[[0, 1], 0], x[[0, 1], 0] + np.array([[3.], [0.]]))
    np.testing.assert_array_equal(adjusted[2, 1], x[2, 1]-4.5)
    np.testing.assert_array_equal(adjusted[3], x[3])
    reverse = consensus(x[::-1, ::-1], line[::-1], drug[::-1, ::-1], dose[::-1, ::-1], plate[::-1])
    np.testing.assert_array_equal(reverse[::-1, ::-1], expected)


def test_refuse_missing_mixed_or_ambiguous():
    x = np.ones((2, 2, 3))
    valid = [x, np.array(['L', 'L']), np.array([['X', 'Y']]*2), x + np.arange(3), np.array(['', ''])]
    for pos, bad in [(0, x * np.nan), (0, x[:1]), (1, np.array(['', 'L'])),
                     (2, np.array([['A', 'A']]*2)), (3, x), (4, np.array(['1', '']))]:
        args = valid.copy()
        args[pos] = bad
        with pytest.raises(ValueError):
            consensus(*args)


def test_consistency_local_control_and_public_access():
    from scripts.repeat_viability_consensus import combine
    x = np.full((2, 2, 3), 100.)
    q = x.copy()
    q[0] -= 5.
    q[1, 0] += 5.
    q[1, 1] -= 5.

    def forecasts(n):
        return {key: np.full((2, 3, 3), n+offset) for key, offset in
                [('pooled_median', -2.), ('boost_raw', 2.), ('joint_no_indicator', 10.),
                 ('full_order', 6.), ('public_switch', 4.)]}

    controls = combine(x, q, forecasts(60.), forecasts(80.))
    for k, expected in dict(local_only=[60, 60], shared_only=[80, 80], equal_share=[70, 70],
                            contrary=[70, 60], pooled_public=[74, 84], consensus=[70, 80]).items():
        np.testing.assert_array_equal(controls[k], np.broadcast_to(np.array(expected)[:, None, None], (2, 3, 3)))
    unbounded = combine(x+5., q+5., forecasts(60.), forecasts(80.))
    np.testing.assert_array_equal(unbounded['consensus'], controls['consensus'] + 7.)
    with pytest.raises(ValueError):
        combine(x, q[:1], forecasts(60.), forecasts(80.))
    with pytest.raises(ValueError):
        combine(x, q, forecasts(60.), forecasts(np.nan))
