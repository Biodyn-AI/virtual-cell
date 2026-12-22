import numpy as np
import pytest
from scripts import systems_shared_winners as audit


def test_local_wins_can_fail_to_transfer():
    a = {'one':{'a':9.,'b':10.1,'c':8.},'two':{'b':19.,'a':20.4}}
    ids,gain,pick,n = audit.screen(a,{'one':10.,'two':20.})
    assert ids==['a','b'] and pick=='b' and n==0
    np.testing.assert_allclose(gain,[[10.,-1.],[-2.,5.]])


def test_ties_and_tolerance():
    a = {'one':{'z':1-1.e-10,'f':.8,'e':.8},'two':{'e':.7,'z':.5,'f':.7}}
    _,_,pick,n = audit.screen(a,dict.fromkeys(a,1.))
    assert pick=='e' and n==2
    with pytest.raises(ValueError):
        audit.screen({'one':{'a':1.},'two':{'b':2.}},dict.fromkeys(a,1.))


def test_equal_units_and_paired_draws():
    v = np.array([[2.,1.,1.5],[1.,.5,.75],[0.,0.,0.]])
    out = audit.paired('person',v)
    assert out['undefined']>0
    assert out['empty_attempts']==0 and out['omissions']==3
    np.testing.assert_allclose(out['omitted_pct'],[[50.,25.]]*3)
    np.testing.assert_allclose(out['gain_pct'],[50.,25.])
    np.testing.assert_allclose(out['worst_omit_pct'],[50.,25.])
    np.testing.assert_allclose(out['limits975_pct'],[[50.,50.],[25.,25.]])


def test_unequal_pairs_have_equal_influence():
    import pandas as pd
    r = pd.DataFrame(dict(pair=['a','b','b'],line=['A','B','A'],date=[1,1,2]))
    values = np.array([[1.,2.],[2.,1.],[4.,5.]])
    weights = audit.growth_weights(r,values)
    np.testing.assert_allclose(weights[0],[2.,2.5])
    np.testing.assert_allclose(weights[1],[3.,3.])
    np.testing.assert_allclose(weights[2],[1.,2.])
