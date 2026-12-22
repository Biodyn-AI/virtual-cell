import numpy as np
from scipy import sparse
import pytest

from vhcell.systems_polysomes_context import (
    split_axis, calibrate, stack_matrix, network_effects, fit_experts, consensus,
)


def test_group_identity_and_fewer_than_four():
    labels=np.repeat(['X','2','22','1','5','6'],[3,3,7,10,2,2])
    folds=split_axis(labels)
    assert np.unique(folds).tolist()==[0,1,2,3]
    assert [int(folds[labels==c][0]) for c in ('1','22','2','X','5','6')]==[0,1,2,3,2,3]
    perm=np.random.default_rng(706).permutation(len(labels))
    np.testing.assert_array_equal(split_axis(labels[perm]),folds[perm])
    with pytest.raises(ValueError):
        split_axis(labels[:6])


def test_recover_shared_effects_and_zero_loads():
    network=sparse.csr_matrix([[1,0],[1,0],[0,1],[0,1],[0,0]],dtype=float)
    observed=np.array([[.4,.4],[.4,.4],[-.4,-.4]])
    # Positive group, negative group, and an isolated gene.
    out=network_effects([network]*3,np.arange(3),np.arange(5),observed)
    assert out.shape==(5,3)
    assert (out[:2]>0).all() and (out[2:4]<0).all() and (out[4]==0).all()
    assert np.max(abs(out))<.4
    with pytest.raises(ValueError):
        network_effects([network]*3,np.arange(3),np.arange(5),observed[:2])


def test_stacking_separates_rotation_and_learns_convex_weights():
    rng=np.random.default_rng(97)
    pred=rng.normal(size=(120,3,4))
    y=pred[:,:,0]*.85+pred[:,:,1]*.15
    avg=consensus(pred,y)
    assert (avg>=-1.e-9).all() and avg.sum()==pytest.approx(1.)
    assert np.mean(abs(y-pred@avg))<.01
    assay=rng.normal(size=(120,3,6))
    support=rng.integers(0,2,size=120)
    z=stack_matrix(pred,assay,support,np.array([0.,1.]))
    y=y+np.array([.5,-.5,.1])
    beta=calibrate(z,y)
    assert np.mean(np.abs(z@beta-y))<.05
    # Row-wise prediction cannot accidentally normalize using another test rotation.
    changed=assay.copy()
    changed[:,2,:]=500.
    other=stack_matrix(pred,changed,support,np.array([0.,1.]))
    np.testing.assert_array_equal(other[:,0],z[:,0])


def test_one_rotation_is_independent_of_other_queries():
    rng=np.random.default_rng(34)
    x=rng.normal(size=(87,3,6))
    sampled=rng.normal(size=(87,3))
    fields=dict(y=sampled,total=rng.normal(size=(87,3)))
    fields['poly']=fields['total']+sampled
    prior=rng.normal(size=(98,13))
    prior[:,:2]=rng.integers(0,2,(98,2))
    blocks=dict(source=prior,permuted=prior[::-1],estradiol=rng.normal(size=(98,5)),
                architecture=rng.normal(size=(98,5)))
    graph=[sparse.eye(98,format="csr")]*3
    fit=fit_experts(np.arange(87),x,fields,blocks,graph,'integrated')
    query=rng.normal(size=(11,6))
    ix=np.arange(87,98)
    first=fit(ix,query,0)
    fit(ix,query*600.,1)
    repeated=fit(ix,query,0)
    assert '696.joint' in first and 'direct_tree' in first and 'graph_pathway' in first
    for name in first:
        assert first[name].shape==(11,) and np.isfinite(first[name]).all()
        np.testing.assert_array_equal(first[name],repeated[name])
    with pytest.raises(ValueError):
        fit(ix,query,3)
    with pytest.raises(ValueError):
        fit(ix-1,query,0)
