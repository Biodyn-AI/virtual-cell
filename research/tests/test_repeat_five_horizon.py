import numpy as np
import pytest
import torch

from scripts.repeat_five_continuous import Extended
from scripts.repeat_five_horizon import folds,partitions,minimum,contrasts,validate,mix,TIMES


def test_participants_reserved_once_with_stable_training_order():
    for n in (17,19,30,39):
        parts=folds(n)
        assert len(parts)==4
        np.testing.assert_array_equal(np.sort(np.concatenate([v for t,v in parts])),np.arange(n))
        for (train,val),(b,d) in zip(parts,folds(n)):
            np.testing.assert_array_equal(train,np.setdiff1d(np.arange(n),val))
            np.testing.assert_array_equal(b,train)
            np.testing.assert_array_equal(d,val)
            assert len(train)>=8 and abs(len(val)-n/4)<1
    with pytest.raises(ValueError):folds(9)


def test_all_reference_rows_used_for_validation_four_times():
    rows=partitions(17)
    assert rows.shape==(16,17,128) and torch.equal(rows,partitions(17))
    assert torch.equal(rows.sort(-1).values,torch.arange(128).expand_as(rows))
    per_pass=rows[:,:,96:].reshape(4,4,17,32).transpose(1,2).reshape(4,17,128)
    assert torch.equal(per_pass.sort(-1).values,torch.arange(128).expand_as(per_pass))
    assert not torch.equal(rows[:,0],rows[:,1])


def test_support_only_predictions_for_people_in_the_held_group():
    torch.manual_seed(74)
    x=torch.randint(1,17,(11,128,5)).double()
    y=torch.randint(1,30,(11,128,6)).double()
    networks=[Extended().double(),Extended().double()]
    val=np.array([5,2])
    p,labels=validate(networks,x,y,val)
    y[:,96:]=0
    q,after=validate(networks,x,y,val)
    assert p.shape==(2,32,64) and labels.shape==(2,32)
    assert np.array_equal(p,q) and not np.array_equal(labels,after)
    np.testing.assert_allclose(q.sum(2),1.,atol=1.e-13)


def test_quadratic_criterion_matches_explicit_outcomes():
    rng=np.random.default_rng(42)
    values=rng.dirichlet(np.ones(64),size=(6,4,32))
    y=rng.integers(64,size=(4,32))
    w=rng.dirichlet(np.ones(6))
    for g,targets in zip(contrasts(values,y),(y,np.roll(y,1,1))):
        residual=mix(values,w)-np.eye(64)[targets]
        assert abs(np.sum(residual**2,axis=-1).mean()-w@g@w)<1.e-12
    with pytest.raises(ValueError):mix(values,w+.01)
    with pytest.raises(ValueError):mix(values,np.array([-1.,2.,0,0,0,0]))


def test_ridge_optimum_with_active_and_inactive_steps():
    assert TIMES==(0,16,64,128,256,384)
    d=np.arange(1,7)*.001
    w,err=minimum(np.diag(d))
    ideal=1/(d+.0001)
    np.testing.assert_allclose(w,ideal/ideal.sum(),rtol=0.,atol=1.e-12)
    assert err<1.e-12
    v,err=minimum(np.outer(d+1,d+1))
    np.testing.assert_allclose(v,[1.,0.,0.,0.,0.,0.],atol=1.e-12)
    assert err<1.e-12
    with pytest.raises(ValueError):minimum(np.full((6,6),np.nan))
    with pytest.raises(ValueError):minimum(-np.eye(6))


def test_solution_remains_optimal_after_reordering():
    rng=np.random.default_rng(2)
    a=rng.standard_normal((6,5))
    g=a@a.T
    w,err=minimum(g)
    order=rng.permutation(6)
    b,_=minimum(g[order][:,order])
    np.testing.assert_allclose(b,w[order],rtol=0.,atol=1.e-12)
    assert err<1.e-11 and w.min()>=0 and abs(w.sum()-1)<1.e-12
