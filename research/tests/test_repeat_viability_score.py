import numpy as np
import pandas as pd
import pytest

from scripts.repeat_viability_score import errors, assignment, field


def test_combine_before_absolute_error_with_all_nine_positions():
    y = np.arange(18.).reshape(2, 3, 3)
    bank = {'low': y-2., 'high': y+6., 'chosen': y}
    names, loss = errors(bank, y)
    assert names == field(['low','high'])+['chosen']
    assert loss.shape == (2, 9, 6)
    np.testing.assert_array_equal(loss[1, 4], [2, 6, 2, 4, 0, 0])
    with pytest.raises(ValueError):
        errors(bank, y[:, :2])


def test_transpose_before_pooling_repeats_and_shuffle_by_line():
    y = np.arange(9.).reshape(3, 3)
    grids = np.stack([y, y.T, y+10, y+50])
    rows = pd.DataFrame(dict(pair=['a/b']*3+['a/c'], line=['X','X','Y','Z'],
                             first=['a','b','a','a'], second=['b','a','b','c']))
    test = assignment(rows, grids, grids, draws=128, permutations=100)
    assert test['pairs'] == 1 and test['cells_and_pairs'] == 2 and test['correct'] == 0
    assert test['random_expected_error'] == 5
    with pytest.raises(ValueError):
        assignment(rows, grids[:1], grids, draws=128, permutations=100)
