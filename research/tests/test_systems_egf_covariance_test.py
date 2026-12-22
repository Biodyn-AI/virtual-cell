import numpy as np
import pytest
from scripts import systems_egf_covariance_test as score


def test_new_field_contains_all_previous_and_all_mixtures():
    names,spec,g = score.field(score.SINGLES,score.NOMINEE,score.CONTROLS,23)
    assert len(names)==len(spec)==1926
    assert {k:len(v) for k,v in g.items()}==dict(field=1820,single=35,historical=782,
        new=1038,controls=425,own_pairs=105,unrestricted=1925)
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert [names[i] for i in g['historical']]==score.transfer.field()[0]
    assert all(23 not in spec[i][:2] for i in g['field'])


def test_verification_recovers_each_interval_and_rejects_bad_omission():
    names,spec,g = score.field(['a','b','c','d'],'c',['a','d'],2)
    y = np.array([[.2,.3],[.4,np.nan],[0.,0.],[.6,.7],[-.2,.3],[.4,.1]])
    x = np.random.default_rng(42).normal(size=(4,6,2))
    chrom = np.array(list('121233'))
    v,n,axis = score.old.totals(y,x,chrom,[0,1],spec)
    rows = score.compare(v,n,names,4,{'c':g},128,637)['c']
    score.audit(v,n,names,rows,g,128)
    rows[0]['omissions'][0] += .02
    with pytest.raises(AssertionError):
        score.audit(v,n,names,rows,g,128)


def test_join_rejects_swapped_predictions_and_missing_entries():
    fold = np.arange(24)%4
    p = np.ones((3,24,3))
    parts = {str(k):dict(ids=np.flatnonzero(fold==k),pred=p[:,fold==k]) for k in range(4)}
    np.testing.assert_equal(score.assemble(parts,fold,3),p)
    parts['1']['ids'][2] = 0
    with pytest.raises(AssertionError):
        score.assemble(parts,fold,3)
