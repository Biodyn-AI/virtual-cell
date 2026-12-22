"""Only other drugs' low singles observed with the same assay panel may contribute."""
import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_surface_panel import controls


def sample():
    rows = pd.DataFrame(dict(experiment=['R']*5, line=['L']*5, plate=['A']*4+['B'],
                             first=['a', 'b', 'c', 'c', 'a'], second=['b', 'c', 'd', 'e', 'f']))
    lows = np.array([[10., 20.], [20., 60.], [60., 80.], [60., 120.], [-1., 70.]])
    return rows, lows


def test_leave_both_agents_out_and_isolate_groups():
    rows, lows = sample()
    p = controls(rows, lows)
    np.testing.assert_array_equal(p[0], [3, 1, 80., 20.])
    np.testing.assert_array_equal(p[-1], [0, 0, 0., 0.])
    lows[0, 0] = 1000.
    lows[0, 1] = lows[1, 0] = -800.
    np.testing.assert_array_equal(controls(rows, lows)[0], p[0])


def test_axis_order_permutation_and_missing_support():
    rows, lows = sample()
    p = controls(rows, lows)
    idx = np.array([3, 0, 1, 4, 2])
    rev = rows.rename(columns={'first': 'second', 'second': 'first'})
    np.testing.assert_array_equal(controls(rev.iloc[idx], lows[idx, ::-1]), p[idx])
    np.testing.assert_array_equal(controls(rows.iloc[:3], lows[:3])[0], [2, 0, 0., 0.])


def test_ties_across_drugs_count_but_conflicting_copies_are_invalid():
    rows, lows = sample()
    lows[2, 1] = 60.
    np.testing.assert_array_equal(controls(rows, lows)[0], [3, 1, 60., 0.])
    lows[1, 0] = 40.
    with pytest.raises(ValueError):
        controls(rows, lows)
    lows[1, 0] = np.nan
    with pytest.raises(ValueError):
        controls(rows, lows)


def test_even_peer_median():
    rows, lows = sample()
    rows.loc[4, 'plate'] = 'A'
    lows[4] = [10., 90.]
    np.testing.assert_array_equal(controls(rows, lows)[0], [4, 1, 85., 15.])
