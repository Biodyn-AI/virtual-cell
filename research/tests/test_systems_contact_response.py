"""Synthetic tests for study 749. No real assays."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from vhcell import systems_contact_response as m


def example():
    rng=np.random.default_rng(42)
    n=64
    a=rng.normal(size=(n,6))
    a[:8,0]=np.nan
    p,d,t,u=[rng.integers(0,4,size=(n,5)) for _ in range(4)]
    g,h,k=[rng.integers(0,8,size=(n,8)) for _ in range(3)]
    inputs=m.Inputs(a,p,d,t,u,g,h,k,np.ones(n)*12,np.ones(n)*360,
                    np.array([10,60,120]),np.arange(n)%4)
    y=rng.normal(size=(n,3))
    y[::3,2]=np.nan
    train=inputs.fold>=2
    y[~train]=np.nan
    return inputs,y,train


def test_strict_holdout_and_no_map_invariance_for_every_component():
    torch.set_num_threads(1)
    x,y,train=example()
    y[0,1]=1.
    with pytest.raises(ValueError):
        m.fit(x,y,train,seeds=(749,),epochs=1,trees=1)
    y[0,1]=np.nan
    changed=replace(x,paired=x.inclusive+100,shifted=x.paired,inclusive=x.shifted,
                    degree=x.degree[::-1].copy(),shift_degree=x.degree,incl_degree=x.degree)
    a=m.fit(x,y,train,seeds=(749,),epochs=1,trees=1)
    b=m.fit(changed,y,train,seeds=(749,),epochs=1,trees=1)
    assert tuple(a)==m.BASE
    for name in ('distal_net_none','distal_neighbors_none','distal_ridge_none','distal_boost_none'):
        np.testing.assert_array_equal(a[name],b[name])
    assert not np.array_equal(a['distal_net'],b['distal_net'])
    assert all(v.shape==(32,3) and np.isfinite(v).all() for v in a.values())


def test_alternate_maps_and_rotated_assignment():
    x,y,train=example()
    z,d=m.variant(x,train,'coupled')
    assert np.any(d)
    zero,absent=m.variant(x,train,'none')
    assert not zero.any() and not absent.any()
    nuisance,no_labels=m.variant(x,train,'degree')
    np.testing.assert_array_equal(z,nuisance)
    assert not no_labels.any()
    raw=m.variant(x,train,'shifted')[1]
    assert not np.array_equal(d,raw)
    np.testing.assert_array_equal(raw,m.variant(replace(x,paired=x.inclusive),train,'shifted')[1])
    rotated=m.variant(x,train,'rotated')[1]
    assert not np.array_equal(rotated,d)
    for k in range(4):
        assert sorted(map(tuple,d[x.fold==k]))==sorted(map(tuple,rotated[x.fold==k]))
    changed=x.paired.copy()
    changed[~train]=0
    np.testing.assert_array_equal(rotated[train],m.variant(replace(x,paired=changed),train,'rotated')[1][train])


def test_row_norm_and_train_only_preprocessing():
    a=np.array([[1.,2.,np.nan],[3.,2.,3.],[100.,10.,np.nan]])
    train=np.array([True,True,False])
    expected=np.array([[-1.,0.,0.],[1.,0.,0.],[5.,0.,0.]])
    np.testing.assert_allclose(m.standard(a,train),expected)
    a[-1]=0
    b=m.binding(np.nan_to_num(a),train,np.nan_to_num(a))
    np.testing.assert_allclose(np.linalg.norm(b,axis=1),[1.,1.,0.],rtol=1.e-6)
    a[-1]=400
    np.testing.assert_array_equal(b[:2],m.binding(np.nan_to_num(a),train,np.nan_to_num(a))[:2])


def test_literal_kernel_with_missing_clocks_and_prior_mass():
    x=np.array([[1.,0.],[.6,.8],[0.,0.],[.8,.6],[0.,1.]])
    p=np.array([[0.,0.],[.6,.8],[1.,0.],[.8,.6],[-1.,0.]])
    q=np.roll(p,1,axis=0)
    train=np.array([True,True,False,False,False])
    y=np.array([[3.,np.nan],[-8.,6.],[np.nan,np.nan],[np.nan,np.nan],[np.nan,np.nan]])
    median=np.array([0.,6.])
    scale=np.array([1.,1.])
    truth=np.zeros((3,2))
    for i in range(2,5):
        for j in range(2):
            weights=[max(.72*(q[i]@p[k])+.28*(x[i]@x[k]),0.)**12 if np.isfinite(y[k,j]) else 0.
                     for k in range(2)]
            truth[i-2,j]=median[j]+sum(weights[k]*np.clip(y[k,j]-median[j],-4.,4.)
                                      for k in range(2) if weights[k])/(1+sum(weights))
    got=m.neighbors(x,p,q,train,y,median,scale,chunk=2)
    np.testing.assert_allclose(truth,got,atol=1.e-8)


def test_lag_and_missingness():
    x,_,_=example()
    k=m.attenuation(replace(x,minutes=np.array([1,12,372])))
    np.testing.assert_allclose(k[0],[.25,.25,.625])
    np.testing.assert_equal(k.shape,(64,3))


def test_regularized_calibration_ties_and_reconstruction():
    y=np.ones((20,3))
    y[0,1]=np.nan
    p=np.ones((4,20,3))
    w,gap=m.calibrate(p,y)
    assert gap<1.e-5
    np.testing.assert_allclose(w,.25,atol=1.e-7)
    p[0]+=2.
    w,gap=m.calibrate(p,y)
    assert gap<1.e-5 and (w[0]<.01).all()
    np.testing.assert_allclose(w.sum(0),1.)
    assert (w>=0).all()
    rng=np.random.default_rng(842)
    cross={k:rng.normal(size=(20,3)) for k in m.BASE}
    base={k:rng.normal(size=(6,3)) for k in m.BASE}
    out,weights,diagnostics=m.combine(base,cross,y)
    assert tuple(out)==m.NAMES and len(out)==22 and len(set(out))==22
    assert m.NAMES[0]=='distal'
    for k,methods in m.STACKS.items():
        w=np.asarray(weights[k])
        compare=np.einsum('kd,kid->id',w,np.stack([np.zeros((6,3)) if key=='zero' else base[key] for key in methods]))
        np.testing.assert_allclose(out[k],compare)
        assert diagnostics[k]<1.e-5
    for name in m.STACKS['distal_none']:
        assert name in ('zero','training_median') or name.endswith('_none')
