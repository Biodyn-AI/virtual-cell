import numpy as np
import pytest
import torch

from scripts.repeat_five_crossfit import design, fit, estimate, hold, issue, METHODS, solve
from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_retrieval import Retrieval


def test_withheld_and_retained_order_and_isolation():
    rng=np.random.default_rng(42)
    x=rng.integers(10,size=(3,128,5))
    y=rng.integers(10,size=(3,128,6))
    idx=np.stack([rng.permutation(128)[:32] for _ in x])
    profiles,paired=hold(x,y,idx)
    for i,held in enumerate(idx):
        np.testing.assert_array_equal(profiles[i,-32:],x[i,held])
        np.testing.assert_array_equal(paired[i],np.delete(y[i],held,axis=0))
    y[np.arange(3)[:,None],idx]=1000
    np.testing.assert_array_equal(hold(x,y,idx)[1],paired)
    idx[2,-1]=idx[2,0]
    with pytest.raises(ValueError):
        hold(x,y,idx)


def test_source_prediction_matches_two_replays_on_ninety_six_examples():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    profiles=torch.randint(18,(2,128,5)).double()
    targets=torch.randint(22,(2,96,6)).double()
    models=[k().double().eval() for k in (Cumulative,Cumulative,Retrieval,Retrieval)]
    g,r,err=estimate(models,profiles,targets,True)
    assert g.shape==r.shape==(2,32,6,64) and err<1.e-9
    for p in (g,r):
        assert p.min()>=0 and p.max()<=1 and np.diff(p,axis=-1).min()>=-1.e-12


def test_columns_for_probability_and_feature_terms():
    rng=np.random.default_rng(423)
    x=rng.normal(size=(8,5))
    g,r=rng.random((2,8,64))
    p=(g+r)/2
    raw=design(g,r,x,False)
    assert raw.shape==(8,64,14)
    np.testing.assert_allclose(raw[:,:,2],4*(p-p.mean(0))*4*p*(1-p))
    np.testing.assert_allclose(raw[:,:,3],4*(g-r)*4*p*(1-p))
    np.testing.assert_allclose(raw[:,:,13],x[:,4,None]*(2*p-1)*4*p*(1-p))
    np.testing.assert_allclose(design(g,r,x).mean(0),0.,atol=1.e-12)


def test_direct_augmented_reference_for_joint_penalty():
    rng=np.random.default_rng(36)
    x=rng.normal(size=(4,23,6))
    y=rng.normal(size=(4,23))
    full=np.zeros((4,23,30))
    full[:,:,:6]=x
    for i in range(4):
        full[i,:,6+i*6:12+i*6]=x[i]
    reference=np.linalg.lstsq(np.vstack([full.reshape(-1,30),np.diag([4.]*6+[16.]*24)]),
                              np.r_[y.ravel(),np.zeros(30)],rcond=None)[0]
    estimates,gap=solve(x.transpose(0,2,1)@x,np.einsum('ipd,ip->id',x,y),True)
    np.testing.assert_allclose(estimates,reference[:6]+reference[6:].reshape(4,6),atol=1.e-11)
    assert gap<1.e-9


def test_complete_fit_and_probability_constraints():
    rng=np.random.default_rng(83)
    x=rng.normal(size=(2,4,32,5))
    y=rng.integers(60,size=(2,4,32,6))
    g,r=np.sort(rng.random((2,2,4,32,6,64)),axis=-1)
    coef,gap=fit(g,r,x,y,True)
    assert gap<1.e-9 and coef.shape==(2,5,6,14)
    model=coef[0]
    z=x[0,0]
    grid,match=g[0,0],r[0,0]
    p,err=issue(grid,match,grid,match,z,model)
    assert p.shape==(8,32,6,64) and err<1.e-9 and len(set(METHODS))==8
    assert np.min(p)>=0 and np.max(p)<=1 and np.diff(p,axis=-1).min()>=-1.e-11
    np.testing.assert_allclose(p[0],.5*(grid+match),atol=1.e-12)
    np.testing.assert_allclose(p[-2],p[-1],atol=1.e-12)
    np.testing.assert_array_equal(coef[:,1],np.broadcast_to(coef[0,1],(2,6,14)))
    np.testing.assert_array_equal(coef[:,2,:,4:],0.)
    order=rng.permutation(len(z))
    p2,_=issue(grid[order],match[order],grid[order],match[order],z[order],model)
    np.testing.assert_allclose(p2,p[:,order],atol=1.e-12,rtol=0.)


def test_no_effect_of_rotating_identical_training_cells():
    x=np.ones((2,4,32,5))
    y=np.zeros((2,4,32,6))
    p=np.full((2,4,32,6,64),.25)
    coef,_=fit(p,p,x,y)
    np.testing.assert_allclose(coef[:,[0,1,2,4]],0.,atol=1.e-10)
