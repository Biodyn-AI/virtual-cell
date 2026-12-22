"""999. Composition sensitivity and exclusion of self in retrospective comparisons."""
import numpy as np
import pytest

from scripts import systems_citrate_kriging_audit as m


def test_drop_one_renormalizes_targets_and_rejects_empty_sets():
    d = np.array([0,0,1])
    mask = np.array([[1,1,1],[1,1,0],[1,0,1]],bool)
    loss = np.arange(18,dtype=float).reshape(3,3,2)
    out = m.people(d,loss,mask,0)
    expected = [(loss[0,1:].mean(0)+loss[1,1])/2,loss[2,2]]
    np.testing.assert_allclose(out,expected)
    mask[0,1:] = False
    with pytest.raises(ValueError):
        m.people(d,loss,mask,0)


def test_point_contributions_and_rival_selection():
    d = np.arange(3)
    mask = np.array([[1,1],[1,1],[1,0]],bool)
    loss = np.array([[[1.,5.,1.],[2.,4.,.5]],[[4.,1.,1.],[5.,.5,1.]],[[3.,4.,1.],[0.,0.,0.]]])
    contribution = m.contributions(d,loss,mask,0)
    np.testing.assert_allclose(contribution,[(0.+1.5+2.)/3.,(.75+2.)/3.])
    table = m.people(d,loss,mask,None)
    vals = np.vstack([np.ones(3)/3,(1.-np.eye(3))/2,np.eye(3)])@table
    item = m.compare("mock",vals,['a','b','c'],2,[0,1],3,[])
    assert item['intervals'][0]['winner']=='a'
    assert item['intervals'][0]['competitors']==2
    np.testing.assert_allclose([r['best'] for r in item['omissions']],vals[1:4,:2].min(1))
    with pytest.raises(ValueError):
        m.compare("mock",vals,['a','b','c'],2,[1,2],3,[])
