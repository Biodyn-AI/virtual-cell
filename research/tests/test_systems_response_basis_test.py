"""Study 777. Preserve earlier mixtures and reselect after chromosome resampling."""
import numpy as np
import pytest
from scripts import systems_response_basis_test as sc


def test_comparison_sets_and_inclusion_of_all_earlier_pairs():
    order = [str(i) for i in range(102)]+sc.local.NEW+sc.distal.NEW+sc.NEW
    labels,spec,g = sc.field(order)
    assert len(labels)==len(spec)==46376
    assert {k:len(v) for k,v in g.items()}==dict(field=45850,single=175,historical=35960,
            new=9890,current=7957,profiles=590,controls=715,own_pairs=525,unrestricted=46375)
    assert set(g['field'])==set(g['historical'])|set(g['new'])
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert set(g['profiles'])<set(g['current'])
    assert all(sc.NOMINEE not in (order[spec[j][0]],order[spec[j][1]]) for j in g['field'])
    earlier = sc.distal.field(order[:155])[0]
    assert [labels[i] for i in g['historical']]==earlier
    controls = [labels[i] for i in g['controls']]
    assert '776.basis_conventional' in controls and '776.profile_boost' in controls
    assert '776.basis_without_network' not in controls and '776.basis_net' not in controls
    assert '747.cis' not in controls and '749.distal_conventional' in controls
    with pytest.raises(ValueError):
        sc.field(order[:-1])


def test_repeat_triggers_and_standalone_decision():
    for key in ('current','profiles','field'):
        assert sc.repeat([dict(model=sc.NOMINEE,comparison=key,gain=.01)])
    for key in ('historical','controls','own_pairs','unrestricted'):
        assert not sc.repeat([dict(model=sc.NOMINEE,comparison=key,gain=.01)])
    assert not sc.repeat([dict(model=sc.NOMINEE,comparison='field',gain=0.)])


def test_all_earlier_totals_including_pairs_must_match():
    previous = np.arange(60.).reshape(2,5,6)
    indices = np.array([0,1,3,7,9,10])
    new = np.zeros((2,5,11))
    new[:,:,indices] = previous
    sc.match_previous(previous,new,indices)
    new[0,0,-1] += .001
    with pytest.raises(AssertionError):
        sc.match_previous(previous,new,indices)


def test_expanded_comparison_uses_each_rivals_minimum_for_each_omission():
    individuals = sc.NEW
    k = len(individuals)
    totals = np.full((1,3,k),9.)
    totals[0,:,0] = 3.
    totals[0,:,1] = [1.,4.,5.]
    totals[0,:,2] = [9.,1.,1.]
    rows = sc.contrasts(totals,np.ones((1,3)),individuals,individuals,{'field':np.arange(1,k)},500)
    row = next(r for r in rows if r['comparison']=='field')
    np.testing.assert_allclose(row['omissions'],[-2.,0.,-.5])
    assert len([r for r in rows if r['model']=='776.basis_net'])==20
