"""Deterministic chronology, assignment and eligibility tests for study 584."""
import numpy as np
from scripts.repeat_live_sequence_order import (
    METHODS,triples,products,features,predict)
from scripts.repeat_live_selection import menu


def example():
    rng=np.random.default_rng(42)
    f=np.tile(np.repeat([4,7],8),12)
    h=np.repeat(np.arange(24,48,2),16)
    z=rng.uniform(.01,.75,(len(f),10))
    z[:,:2]=[.2,.1]
    y=np.zeros(96,bool)
    y[[0,9,10,34,36,37,48,76]]=1
    x=rng.normal(size=(len(f),30))
    x[:,0]=h
    seq=rng.normal(size=(len(f),5,4))
    seq[:,0,2:]=0.
    xy=rng.normal(size=(len(f),2))
    scale=np.ones(len(f))
    return z,x,f,np.arange(len(h)),seq,xy,scale,y


def test_order_sign_and_simultaneity():
    u=np.array([[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]]])
    co,order=products(u)
    np.testing.assert_array_equal(co,np.zeros((1,3)))
    np.testing.assert_allclose(order,np.ones((1,3)))
    same,reverse=products(u[:,::-1])
    np.testing.assert_array_equal(same,co)
    np.testing.assert_allclose(reverse,-order)
    u[0,1]=u[0,0]
    c,d=products(u)
    np.testing.assert_allclose(c,0.)
    np.testing.assert_allclose(d,[[0.,2.,0.]])


def test_backward_displacement_and_pair_exclusion_even_at_same_center():
    seq=np.zeros((2,5,4))
    seq[0,4,:]=[1.,2.,4.,0.]
    seq[1,4,2]=4.
    xy=np.zeros((2,2))
    raw=triples(seq,xy,np.ones(2),correct=False)
    np.testing.assert_allclose(raw[0,0],[1/1.05,2/2.05,np.log(17)/(.05+np.log(17))])
    zero=triples(seq,xy,np.ones(2))
    np.testing.assert_allclose(zero[:,:,2],0.)
    seq[1,4,2]=1.
    distinct=triples(seq,xy,np.ones(2))
    np.testing.assert_allclose(distinct[:,0,2],np.log(13)/(.05+np.log(13)))
    np.testing.assert_allclose(triples(seq[:1],xy[:1],np.ones(1)),raw[:1])


def test_common_motion_cancellation_and_zero_changes():
    _,_,_,_,seq,xy,scale,_=example()
    seq=seq[:12]
    before=triples(seq,xy[:12],scale[:12])
    seq[:,:,2:]+=np.arange(5)[:,None]*np.array([.5,2.])
    after=triples(seq,xy[:12],scale[:12])
    np.testing.assert_allclose(before,after,atol=1.e-13,rtol=0.)
    np.testing.assert_array_equal(triples(seq*0,xy[:12],scale[:12]),np.zeros_like(before))


def test_clock_isolation_and_reassign():
    z,x,f,ix,seq,xy,scale,y=example()
    stages=features(x[:,0],f,ix,seq,xy,scale)
    for t in range(24,48,2):
        take=x[:,0]==t
        one=features(x[take,0],f[take],ix[take],seq[take],xy[take],scale[take])
        for k in stages:np.testing.assert_array_equal(one[k],stages[k][take])
    np.testing.assert_allclose(stages['joint'][:8,:3],stages['reassign'][:8,:3])
    np.testing.assert_allclose(stages['reassign'][:8,3:],np.roll(stages['joint'][:8,3:],1,axis=0))
    np.testing.assert_allclose(stages['joint'][:,:3],stages['scramble'][:,:3])
    assert np.max(abs(stages['joint'][:,3:]-stages['scramble'][:,3:]))>.01


def test_permutation_and_rotation():
    z,x,f,ix,seq,xy,scale,y=example()
    stage=features(x[:,0],f,ix,seq,xy,scale)
    order=np.random.default_rng(3).permutation(len(f))
    rot=np.array([[0.,1.],[-1.,0.]])
    seq[:,:,2:]=seq[:,:,2:]@rot
    transformed=features(x[order,0],f[order],ix[order],seq[order],xy[order]@rot+1,scale[order])
    for key in stage:np.testing.assert_allclose(stage[key][order],transformed[key],atol=1.e-13,rtol=0.)


def test_temporal_fit_and_reversal():
    z,x,f,ix,seq,xy,scale,y=example()
    stage=features(x[:,0],f,ix,seq,xy,scale)
    ans,coef,trees=predict(z,x,f,y,stage)
    assert ans.shape==(96,16) and np.isfinite(ans).all() and ans.min()>=0 and ans.max()<=1
    np.testing.assert_array_equal(ans[:,0],menu(z[96:])[:,0])
    assert np.max(abs(ans[:,-1]-ans[:,METHODS.index('sequence_reverse')]))>1.e-6
    with np.testing.assert_raises(ValueError):predict(z,x,f,y[:-1],stage)
    x[-1,0]=48
    with np.testing.assert_raises(ValueError):predict(z,x,f,y,stage)


def test_invalid_trajectory_or_time_rejected():
    z,x,f,ix,seq,xy,scale,y=example()
    for bad in (scale*0,scale*np.nan):
        with np.testing.assert_raises(ValueError):features(x[:,0],f,ix,seq,xy,bad)
    seq[0,0,2]=.01
    with np.testing.assert_raises(ValueError):features(x[:,0],f,ix,seq,xy,scale)
