import numpy as np
from scripts import growth1101_verify as audit


def test_reselection_computes_prior_and_restores_1087_nominees():
    original = np.full((2,57),6.)
    original[1,45] = 4.
    extra = np.full((2,5),7.)
    extra[:,4] = [3.,7.]
    full = np.array([4.,1.])
    current = np.full((2,20),9.)
    current[:,4] = [5.,2.]
    current[:,-1] = .01
    out = audit.recompute(original,extra,full,current)
    np.testing.assert_array_equal(out,[[3.,3.,3.,3.,3.,5.],[6.,4.,2.,2.,1.,2.]])


def test_one_failed_omission_prevents_two_site_claim():
    positive = {'negative':0,'gain':.1,'ci':{'0.975':[.01,.2]}}
    a = {'A':positive}
    b = {'A':dict(positive,negative=1)}
    assert audit.common([a,b])==dict(point=['A'],omissions=[],limits=['A'],both=[])
