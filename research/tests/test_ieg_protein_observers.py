import numpy as np
import pytest

from vhcell.ieg_protein import protein_observers, protein_trace


TABLE = '\tFos\tMyc\nfree\t1\t0\nbound\t2\t0\nmyc\t0\t1\n'
IDS = ('bound', 'free', 'myc')
LOCATIONS = {'free': 'cyt', 'bound': 'nuc', 'myc': 'nuc'}
VOLUMES = {'cyt': 4e-12, 'nuc': 1e-12}


def test_whole_cell_amounts_count_each_moiety_in_its_compartment():
    observers = protein_observers(TABLE, 'FOS,MYC', IDS, LOCATIONS, VOLUMES)
    states = np.array([[1., 3.], [2., 1.], [2., 3.]])
    trace = protein_trace(states, observers)
    np.testing.assert_allclose(trace['FOS']['nmol'], [1e-11, 1e-11], atol=0)
    np.testing.assert_allclose(trace['FOS']['own_initial_fold'], [1., 1.], atol=0)
    assert trace['MYC']['own_initial_fold'] == [1., 1.5]


@pytest.mark.parametrize('selection', ['FOS,FOS', 'UNMAPPED', ''])
def test_invalid_selections(selection):
    with pytest.raises(ValueError):
        protein_observers(TABLE, selection, IDS, LOCATIONS, VOLUMES)


def test_missing_member_and_duplicate_table_rows_raise():
    for ids, table in [(IDS[1:], TABLE), (IDS, TABLE + 'free\t1\t0\n')]:
        with pytest.raises(ValueError):
            protein_observers(table, 'FOS', ids, LOCATIONS, VOLUMES)


def test_zero_baseline_has_amount_but_undefined_fold():
    observers = protein_observers(TABLE, 'MYC', IDS, LOCATIONS, VOLUMES)
    assert protein_trace(np.array([[0., 0.], [0., 0.], [0., 1.]]), observers)['MYC']['own_initial_fold'] is None
