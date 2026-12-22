import numpy as np
import pytest
from scipy.special import expit,logit
from scripts.repeat_live_beta import METHODS,terms,calibrate,crossfit,mixture,forecasts
from scripts.repeat_live_specific import forecasts as previous

def example(seed=507):
    rng=np.random.default_rng(seed)
    h=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(h),6))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    birth=rng.integers(2,size=len(h))
    y=rng.integers(2,size=len(h)//2)
    return z,birth,h,f,np.arange(len(h)),y




def test_identity_and_temperature():
    z,b,h,f,ix,y=example()
    p=np.linspace(0.,1.,len(z))
    p0=p.clip(.00001,.99999)
    base,x=terms(z,p)
    np.testing.assert_allclose(expit(base+x@[0.,1.,1.,0.]),p0,atol=1.e-14)
    np.testing.assert_allclose(base+x@[0.,.75,.75,.3],
        .75*logit(p0)+.25*logit(z[:,0])+.3*(logit(z[:,1])-logit(z[:,0])),atol=1.e-13)


def test_weighted_objective_and_two_equal_slopes():
    z,b,h,f,ix,y=example()
    n=len(y)
    f[0]=8
    for name in ('joint','equal','simple','intercept','no_rate','no_bias'):
        design=terms(z[:n],z[:n,4])
        coef,check=calibrate(*design,y,f[:n],name)
        assert coef[1]>=0 and coef[2]>=0 and check<1.e-6
        if name in ('equal','simple'):assert coef[1]==coef[2]
        if name in ('no_rate','simple'):assert coef[3]==0
        if name=='no_bias':assert coef[0]==0
        if name=='intercept':np.testing.assert_array_equal(coef[1:],[1.,1.,0.])
        t=(y.sum()+16.)/(y.sum()+32.)
        def cost(w):
            logodds=design[0]+design[1]@w
            loss=np.logaddexp(0.,logodds)-y*logodds
            return n*np.mean([loss[f[:n]==k].mean() for k in np.unique(f[:n])])+8.*sum((w-[0,t,t,0])**2)
        for direction in (np.array([0.,1.,1.,0.]),np.array([1.,0.,0.,0.])):
            if (direction[0] and name=='no_bias') or (direction[1] and name=='intercept'):continue
            for sign in (-1,1):
                neighbor=coef+direction*sign*.0001
                if min(neighbor[1:3])>=0:assert cost(neighbor)>=cost(coef)-1.e-10


def test_crossfit_labels_cannot_change_own_held_predictions():
    z,b,h,f,ix,y=example()
    n=len(y)
    before,_,_=crossfit(z[:n],b[:n],f[:n],y)
    for k in np.unique(f[:n]):
        held=f[:n]==k
        changed=y.copy()
        changed[held]=1-changed[held]
        after,_,_=crossfit(z[:n],b[:n],f[:n],changed)
        np.testing.assert_array_equal(before[held],after[held])
        direct,_=mixture(z[:n][~held],b[:n][~held],f[:n][~held],y[~held],z[:n][held],b[:n][held])
        np.testing.assert_array_equal(direct,before[held])
    with pytest.raises(ValueError):crossfit(z[:n],b[:n],np.zeros(n),y)


def test_replay_prior_forecasts_and_no_positive_labels():
    # Use the same synthetic packet as the frozen 503 test for exact replay.
    z,b,h,f,ix,y=example(503)
    for labels in (y,np.zeros_like(y)):
        old,_=previous(z,b,h,f,labels)
        p,stats=forecasts(z,b,h,f,labels)
        np.testing.assert_allclose(stats['nested'],old[:,-1],atol=1.e-11,rtol=0.)
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and p.shape==(54,11)
        assert METHODS[-1]=='beta_joint'
        assert stats['maximum_gap']<1.e-6
        coef=stats['coefficients'][METHODS[-1]]
        base,x=terms(z[54:],old[:,-1])
        np.testing.assert_allclose(p[:,-1],expit(base+x@coef),atol=1.e-11,rtol=0.)


def test_isolation_and_permutations():
    z,b,h,f,ix,y=example()
    p,_=forecasts(z,b,h,f,y)
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],b[perm],h[perm],f[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-7,rtol=0.)
    z[-3:]=.25
    q,_=forecasts(z,b,h,f,y)
    np.testing.assert_allclose(q[:-3],p[:-3],atol=1.e-13,rtol=0.)


def test_refuse_future_labels_and_invalid_times():
    z,b,h,f,ix,y=example()
    with pytest.raises(ValueError):forecasts(z,b,h,f,np.r_[y,1])
    h[-2]=48
    with pytest.raises(ValueError):forecasts(z,b,h,f,y)

def test_mixture_against_original_simplex_and_independent_optimizer():
    from scripts.repeat_live_specific import augmented,inputs,memberships
    from scripts.repeat_live_switch import learn
    z,b,h,f,ix,y=example()
    n=len(y)
    s=z[:,[3,5]].mean(1)
    group=memberships(b,s/(s+z[:,0]))
    for labels in (y,np.zeros_like(y)):
        expanded=augmented(z[:n],group[:n],labels,f[:n],(.5,1.,1.,2.))
        prior=np.zeros(14)
        prior[[1,4]]=[32./(labels.sum()+32.),labels.sum()/(labels.sum()+32.)]
        w,_=learn(*expanded,prior,.125*len(expanded[0])/n)
        expected=((group[n:]@w)*inputs(z[n:])).sum(1)
        p,gap=mixture(z[:n],b[:n],f[:n],labels,z[n:],b[n:])
        np.testing.assert_allclose(p,expected,atol=1.e-11,rtol=0.)
        assert abs(gap)<1.e-6
        full,_=forecasts(z,b,h,f,labels)
        assert np.isfinite(full).all()
