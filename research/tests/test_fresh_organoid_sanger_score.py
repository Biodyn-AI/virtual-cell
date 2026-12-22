import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_score import family_gain,measure


def test_primary_uncertainty_reselects_the_best_competing_family_member():
    losses={'p':[1.,1.,1.,1.],'a':[0.,0.,4.,4.],'b':[4.,4.,0.,0.]}
    s=family_gain(losses,'p')
    assert s['gain']==1. and s['strongest'] in ('a','b')
    assert s['bootstrap_95'][0]<0<s['bootstrap_95'][1]


def test_constant_gene_prior_gets_half_credit_for_donor_ties():
    y=np.array([[-2.,0,1.],[-1.,1.,0.],[0.,2.,-1.]])
    p=np.repeat(y.mean(0)[None,:],len(y),axis=0)
    res=measure(y,p,np.array(['brain','brain','lung']))
    assert res['donor_concordance']==.5 and res['within_tissue_concordance']==.5
    assert res['mae']==pytest.approx(np.abs(y-p).mean())
