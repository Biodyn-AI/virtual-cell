import numpy as np
import pandas as pd
from scripts import growth1101_replay as audit


def test_equal_pairs_per_stratum_and_unchanged_control():
    frame = pd.DataFrame([(s,j) for s in ('A','B') for j,n in enumerate([20,1,2,4,50,21])
                          for _ in range(n)],columns=['site','pair'])
    weights,group = audit.recompute(frame,0)
    for k in range(3):
        np.testing.assert_allclose(weights[group==k,0].sum(),1/3)
    np.testing.assert_allclose(weights.sum(0),np.ones(5))
    np.testing.assert_allclose(weights[frame.pair==1,-1].sum(),.25)


def test_pair_risk_counts_singletons_only_once():
    pair = np.array(['a','b','b'])
    estimates = np.array([[1.,4.],[4.,0.],[8.,2.]])
    out = audit.risk(pair,np.zeros(3),estimates,['direct','balanced'])
    assert out['all']['direct']==3.5
    assert out['one']['balanced']==4.
    assert out['small']['direct']==6.
    assert out['large'] is None
