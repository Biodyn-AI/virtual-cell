import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_nomination_v2 import local_features, source_transfer, paired_hits


def test_local_features_exclude_held_and_missing():
    previous=np.array([[-.8,-.4],[-.2,np.nan],[-.6,-.7]])
    changed=previous.copy();changed[0]=[15.,-20.]
    np.testing.assert_allclose(local_features(previous,exclude=0),local_features(changed,exclude=0))
    assert np.isfinite(local_features(previous,exclude=0)).all()
    assert not np.array_equal(local_features(previous),local_features(changed))


def test_external_rna_is_query_inductive_and_cis_is_directional():
    x=np.arange(80,dtype=float).reshape(40,2)/50
    y=np.where(x<.8,-1.,0.)
    observed=source_transfer(x,y,x[[3,35]])
    single=source_transfer(x,y,x[[3]])
    np.testing.assert_allclose(single,observed[:1],atol=1e-6)
    assert (observed[0,:,3]>observed[1,:,3]).all()
    assert np.isfinite(observed).all()


def test_top_targets_and_matching_leave_tissues_intact():
    truth=np.array([[1,0,0],[0,1,0],[0,0,1]],dtype=bool)
    ranks=np.array([[0],[1],[2]])
    out=paired_hits(truth,ranks,np.array(['A','A','B']))
    assert out['hits']==[1,1,1]
    assert out['paired_donors']==2 and out['within_tissue_matched']==1 and out['within_tissue_swapped']==0
    assert out['permutation_p']==.5


def test_exact_budget_ties_and_reselected_baseline():
    from organoid_nomination_v2_score import top, strongest_gain
    scores=np.array([[7.,6.,6.,6.]])
    np.testing.assert_array_equal(top(scores,np.array(['Z','D','A','B']),2),[[0,2]])
    out=strongest_gain(np.array([1.,1.]),{'first':[1.,0.],'second':[0.,1.]})
    assert out['difference']==.5 and out['ci95'][0]==0


def test_portable_query_reorders_rna_and_rejects_missing_or_negative():
    from predict_organoid_nomination_v2 import read_query
    q=dict(genes=np.array(['B','A','extra']),tpm=np.array([[3.,7.,1.]]),ids=np.array(['donor']))
    ids,x=read_query(q,np.array(['A','B']))
    np.testing.assert_array_equal(ids,['donor']);np.testing.assert_array_equal(x,[[3.,2.]])
    with pytest.raises(ValueError):read_query(q,np.array(['A','C']))
    with pytest.raises(ValueError):read_query({**q,'tpm':np.array([[-1.,7.,1.]])},np.array(['A','B']))
