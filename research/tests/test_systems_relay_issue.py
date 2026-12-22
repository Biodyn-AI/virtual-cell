import numpy as np
import pytest

from scripts.systems_relay_issue import compare, verify_axis


def test_replay_checks_every_array():
    ref = dict(genes=['A'],nodes=['A'],minutes=[0],partners=[],forced=[],rna=np.zeros((1,1)))
    assert compare({'rna':ref['rna']},ref)==0.
    with pytest.raises(ArithmeticError):
        compare({'rna':ref['rna']+1.e-9},ref)
    with pytest.raises(ValueError):
        compare({},ref)


def test_reference_must_use_same_site_order_and_early_times():
    graph = dict(accession=['A'],residue=['T'],position=[5],substrate_gene=[0])
    observations = graph.copy()
    graph['nodes'] = ['Y']
    latent = dict(nodes=['Y'],minutes=np.array([0,5,15]))
    verify_axis(graph,observations,latent,np.arange(30))
    with pytest.raises(ValueError):
        verify_axis(graph,observations,latent,np.arange(0,30,2))
    with pytest.raises(AssertionError):
        verify_axis(graph,dict(observations,position=[4]),latent,np.arange(30))
