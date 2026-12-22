import numpy as np
import pytest

from scripts.repeat_surface_data import input_order, marker_indices
from scripts.repeat_surface_data import BACKBONE, TARGETS


def test_surface_markers_do_not_confuse_cd4_with_cd45():
    panel = [*BACKBONE, *TARGETS, 'CD45', 'CD8a']
    panel[panel.index('CD4')] = 'CD4-1'
    panel[panel.index('CD226')] = 'DNAM_1_CD226'
    assert marker_indices(panel) == list(range(27))
    with pytest.raises(ValueError):
        marker_indices(panel + ['CD4'])


def test_donor_split_independent_of_row_order():
    ids = np.array(['b', 'c', 'a', 'd'])
    x = np.arange(4).reshape(-1, 1)
    first = input_order('S1', ids, x)
    second = input_order('S1', ids[::-1], x[::-1])
    assert len(first) == 3
    np.testing.assert_equal(ids[first], ids[::-1][second])

