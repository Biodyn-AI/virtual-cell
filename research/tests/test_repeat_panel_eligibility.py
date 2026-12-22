import numpy as np
import pytest
from scripts.repeat_nih_visits import Cell
from scripts.repeat_panel_eligibility import first_visit, select


def test_one_within_pool_specimen_per_donor_chosen_on_visible_cells_only():
    rows = [('d', 's', '10')]*900 + [('d', 's', '2')]*900 + [('d', 't', '3')]*900
    rows += [('e', 'x', '2')]*700 + [('e', 'x', '3')]*700 + [('f', 'z', '3')]*896
    ids = np.array([f'barcode-{i}' for i in range(len(rows))])
    visible = np.ones((len(rows), 20), dtype=np.int32)
    visible[1800:2100] = 0
    chosen = select('study', rows, ids, visible)
    assert set(chosen) == {'d', 'f'}
    sample, pool, order, eligible = chosen['d']
    assert (sample, pool, eligible) == ('s', '2', 900)
    assert len(set(order)) == 896 and min(order) >= 900 and max(order) < 1800
    reversed_order = select('study', rows[::-1], ids[::-1], visible[::-1])['d'][2]
    np.testing.assert_array_equal(ids[order], ids[::-1][reversed_order])


def test_nih_no_later_substitution_or_cross_lane_aliases():
    keys = {('B1', 'A', 'HTO1'): 'T0', ('B1', 'A', 'HTO2'): 'T1',
            ('B1', 'B', 'HTO1'): 'T1', ('B2', 'C', 'HTO2'): 'HC'}
    records = [(Cell('A', 'T1', 'B1', 1, 'X'), True),
               (Cell('B', 'T1', 'B1', 1, 'Y'), False),
               (Cell('C', 'HC', 'B2', 4, 'Y'), True)]
    lookup = first_visit(keys, records)
    assert lookup == {('B1', 1): {'Y': ('B', 'T1', '1')}, ('B2', 4): {'Y': ('C', 'HC', '2')}}
    with pytest.raises(ValueError):
        first_visit(keys, records + records)
