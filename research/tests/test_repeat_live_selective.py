"""Numerical and temporal safeguards for study 548."""
import numpy as np
import pytest
from scripts.repeat_live_affine import anchor,fit,spatial
from scripts.repeat_live_selective import METHODS,project,redistribute,forecasts


def reference(raw,b,cap=True):
    # Rearrangement guarantees a minimizer sorted like raw. Enumerate every
    # pair of counts at 0 and 1, solving the residual ball on each face.
    order=np.argsort(raw)
    n=len(b)
    best=np.sort(b)
    target=raw[order]
    for zeros in range(n):
        for end in range(zeros+1,n+1):
            ones=n-end
            center=(b.sum()-ones)/(end-zeros)
            if not 0.<=center<=1.:continue
            local=target[zeros:end]
            deviation=local-local.mean()
            if cap:
                budget=b@b-ones-(end-zeros)*center**2
                if budget< -1.e-12:continue
                if deviation@deviation>budget and np.ptp(local)>0:
                    deviation*=np.sqrt(max(budget,0.)/(deviation@deviation))
            x=np.r_[np.zeros(zeros),center+deviation,np.ones(ones)]
            if 0.<=x.min() and x.max()<=1. and np.sum((x-target)**2)<np.sum((best-target)**2):
                best=x
    return best[np.argsort(order)]


@pytest.mark.parametrize('cap',[False,True])
def test_bounded_projection_including_active_boxes(cap):
    rng=np.random.default_rng(548)
    for n in (3,6,14):
        for i in range(24):
            b=rng.beta(.8,2,n)
            raw=rng.beta(.4,.4,n)
            if i%2:b=1-b
            q=project(raw,b,cap)
            np.testing.assert_allclose(q,reference(raw,b,cap),atol=2.e-11,rtol=0.)
            assert abs(q.sum()-b.sum())<1.e-10 and q.min()>=0 and q.max()<=1
            if cap:assert q@q<=b@b+1.e-11
            np.testing.assert_allclose(project(raw[::-1],b[::-1],cap),q[::-1],atol=1.e-12)


def test_constant_singleton_and_no_spread_increase():
    for b in (np.array([.3]),np.array([.4,.4]),np.ones(2),np.zeros(2)):
        np.testing.assert_array_equal(project(np.arange(len(b)),b),b)
    b=np.array([.03,.12,.15])
    r=np.array([.08,.12,.10])
    np.testing.assert_allclose(project(r,b),r,atol=1.e-14)
    q=project(np.array([1.,0.,0.]),b)
    assert q[0]>.15 and abs(q@q-b@b)<1.e-13
    with pytest.raises(ValueError):project(np.array([1.,0.,np.nan]),b)


def test_redistribution_has_local_support_and_permutation_invariance():
    f=np.array([0,0,0,0,0,1,1,1,1])
    h=np.array([36,36,36,38,38,36,36,36,38])
    b=np.array([.025,.03,.20,.05,.8,.25,.4,.6,.5])
    flag=(b>=.03)&(np.arange(len(b))!=4)
    raw=1.-b
    q=redistribute(raw,b,flag,f,h)
    np.testing.assert_allclose(q[1:3],[.2,.03],atol=1.e-14)
    np.testing.assert_array_equal(q[[0,3,4,8]],b[[0,3,4,8]])
    assert abs(q[1]-.20)<1.e-14
    np.testing.assert_allclose(q[5:8],project(raw[5:8],b[5:8]),atol=1.e-14)
    order=np.array([8,3,4,0,5,7,6,2,1])
    got=redistribute(*(v[order] for v in (raw,b,flag,f,h)))
    np.testing.assert_allclose(got,q[order],atol=1.e-14)


def sample():
    rng=np.random.default_rng(884)
    hour=np.repeat(np.arange(24,48,2),18)
    field=np.tile(np.repeat([0,1],9),12)
    ix=rng.permutation(len(hour))
    z=rng.uniform(.002,.18,size=(len(ix),4))
    z[::4,2:]=1.e-4
    xy=rng.normal(size=(len(ix),5,2))
    y=rng.binomial(1,.13,size=len(ix)//2)
    return xy,z,field,hour,ix,y


def test_alignment_known_motion_frozen_and_active_sets():
    xy,z,f,h,ix,y=sample()
    p,stats,mask=forecasts(xy,z,f,h,ix,y)
    assert len(METHODS)==14 and METHODS[-1]=='selective_joint'
    arms={k:p[:,j] for j,k in enumerate(METHODS)}
    n=len(y)
    base=anchor(z,y.sum())
    support,features=spatial(xy,f,h,ix)
    ref=fit(features['joint'],base,y,f[:n],support)[0]
    high=(base[n:]>=.03)&support[n:]
    np.testing.assert_array_equal(high,mask)
    np.testing.assert_allclose(arms['selective_frozen_raw'],np.where(high,ref,base[n:]))
    assert stats['early']['selected']==int((support[:n]&(base[:n]>=.03)).sum())
    np.testing.assert_array_equal(arms['selective_joint'][~high],base[n:][~high])
    for key in ('selective_joint','selective_sum','selective_frozen','selective_ordinary'):
        assert abs(arms[key].sum()-base[n:].sum())<1.e-9
    for key in ('selective_joint','selective_ordinary','selective_whole','selective_rotated'):
        assert np.sum(arms[key]**2)<=np.sum(base[n:]**2)+1.e-10


def test_other_query_images_cannot_change_predictions():
    xy,z,f,h,ix,y=sample()
    p=forecasts(xy,z,f,h,ix,y)[0]
    mask=((h>=40)|((f==1)&(h>=36)))
    xy[mask]*=4.
    z[mask]=.19
    q=forecasts(xy,z,f,h,ix,y)[0]
    np.testing.assert_array_equal(p[~mask[len(y):]],q[~mask[len(y):]])


def test_degenerate_selection_and_temporal_rejection():
    xy,z,f,h,ix,y=sample()
    z[:]=.001
    p,stats,mask=forecasts(xy,z,f,h,ix,y)
    assert not mask.any() and stats['early']['selected']==0
    np.testing.assert_allclose(p[:,-1],.001,atol=1.e-15)
    with pytest.raises(ValueError):forecasts(xy,z,f,h,ix,np.r_[y,1])
    h[-1]=48
    with pytest.raises(ValueError):forecasts(xy,z,f,h,ix,y)
