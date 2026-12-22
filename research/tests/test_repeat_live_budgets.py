"""Small exact checks for per-hour division risk bounds."""
from itertools import product
import numpy as np
import pytest
from scripts.repeat_live_budgets import aggregate, combine, loss, release, clocks, minimal
from scripts.repeat_live_concentration import Budget


def sample():
    p=np.array([[.2,.7],[.7,.3],[.3,.5],[.4,.4],[.4,.4],[.4,.4],[0.,0.],[.2,.2]])
    lag=np.array([1,-1,0,1,-1,1,1,0])
    f=np.array([10,10,10,10,10,10,11,11])
    h=np.array([36,36,36,38,38,38,36,40])
    return p,lag,f,h


@pytest.mark.parametrize('fixed',[True,False])
@pytest.mark.parametrize('recording',[True,False])
def test_matches_independent_552(fixed,recording):
    p,lag,f,h=sample()
    stats=aggregate(p,lag,f,h)
    if recording:
        stats=combine(stats)
    for j in range(p.shape[1]):
        old=Budget(p[:,j],lag,f,np.zeros_like(h) if recording else h,np.ones(len(h),bool))
        for x in (1.,1.5,2.,5.,np.inf):
            np.testing.assert_allclose(loss(stats,fixed,x)[:,:,j],old.score(x,fixed),atol=2.e-14)


def test_literal_small_grid_and_fixed_sum():
    q=np.array(list(product(np.arange(11)/10.,repeat=3)))
    p=np.array([[.1,.4,.7],[.7,.4,.1]]).T
    for outcomes in product([0,1],repeat=3):
        y=np.array(outcomes)
        bag=aggregate(p,y,np.zeros(3),np.full(3,36))
        for fixed in (True,False):
            candidates=q[(q*q).sum(1)<=p[:,0]@p[:,0]+1.e-12]
            if fixed:
                candidates=candidates[abs(candidates.sum(1)-1.2)<1.e-12]
            best=((candidates-y)**2).mean(1).min()
            assert np.max(loss(bag,fixed))<=best+1.e-13


def test_free_envelope_covers_an_imagewise_convex_mixture():
    p,lag,f,h=sample()
    stats=aggregate(p,lag,f,h)
    weight=(h-36)/4.
    mixed=p[:,0]*weight+p[:,1]*(1.-weight)
    out=loss(aggregate(mixed[:,None],lag,f,h),False)
    upper=loss(stats,False,envelope=True)
    assert upper.shape==(2,2,1) and np.all(upper<=out+1.e-14)
    with pytest.raises(ValueError):
        loss(stats,True,envelope=True)


def test_mask_frees_only_corresponding_times():
    p,lag,f,h=sample()
    stats=aggregate(p,lag,f,h)
    q=release(stats,0)
    assert q.shape==(2,2,64)
    np.testing.assert_allclose(q[:,:,0],loss(stats,False)[:,:,0],atol=1.e-14)
    np.testing.assert_allclose(q[:,:,63],0.,atol=1.e-14)
    assert clocks(5)==(36,40)
    assert q[1,0,1]==0. and q[1,0,2]==.5
    assert np.all(q[:,:,2]<=q[:,:,0])
    assert np.all(q[:,:,6]<=q[:,:,4])
    assert minimal([6,3,7,63])==[3,6]
    assert minimal([5,7,63,0])==[0]
    assert minimal([])==[]


def test_order_independence_and_bad_inputs():
    p,lag,f,h=sample()
    ids=np.arange(len(f))[::-1]
    a=aggregate(p,lag,f,h)
    b=aggregate(p[ids],lag[ids],f[ids],h[ids])
    for fixed in (True,False):
        np.testing.assert_allclose(loss(a,fixed),loss(b,fixed),atol=1.e-14)
    for bad in (np.zeros(len(h)),np.full(len(h),48)):
        with pytest.raises(ValueError):
            aggregate(p,lag,f,bad)
    with pytest.raises(ValueError):
        aggregate(p,lag-20,f,h)
    with pytest.raises(ValueError):
        loss(a,False,.5)
    with pytest.raises(ValueError):
        aggregate(p*2,lag,f,h)
