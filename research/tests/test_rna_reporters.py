import numpy as np
import pytest

from vhcell.rna_reporters import select_rna, rna_trace


def test_named_source_coordinates_are_selected_in_user_order():
    species=('ag_A','m_B','A','m_A')
    assert select_rna(species,' A, B ') == {'A':3,'B':1}
    assert select_rna(species,'all') == {'B':1,'A':3}
    for invalid in ('A,A','A,','B,missing','all,B'):
        with pytest.raises(ValueError):
            select_rna(species,invalid)


def test_own_baseline_and_exactly_unidentifiable_fold():
    state=np.array([[9.,10.,1.],[2.,4.,3.],[0.,4.,6.]])
    a=rna_trace(state,{'A':1,'B':2})
    assert a['A']=={'nM':[2.,4.,3.],'own_initial_fold':[1.,2.,1.5]}
    assert a['B']=={'nM':[0.,4.,6.],'own_initial_fold':None}
    with pytest.raises(ValueError):
        rna_trace(np.array([[1.,-1.]]),{'A':0})


def test_silent_baseline_roundoff_is_disclosed_without_creating_a_fold():
    reported = rna_trace(np.array([[0.,-2e-20,4e-20]]),{'silent':0}, absolute_tolerance=1e-12)['silent']
    assert reported['nM'] == [0.,-2e-20,4e-20]
    assert reported['own_initial_fold'] is None
    assert reported['negative_roundoff_nM'] == -2e-20
    with pytest.raises(ValueError):
        rna_trace(np.array([[0.,-1.e-3]]),{'silent':0},absolute_tolerance=1e-12)


@pytest.mark.parametrize('first', [-1e-30,1e-30])
def test_baseline_at_solver_resolution_has_no_ratio(first):
    reported = rna_trace(np.array([[first,0.,1e-20]]), {'silent':0}, absolute_tolerance=1e-12)['silent']
    assert reported['nM'][0] == first
    assert reported['own_initial_fold'] is None
