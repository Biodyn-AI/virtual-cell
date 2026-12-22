import numpy as np
import pytest
from scipy.special import expit,logit
from scripts.repeat_live_odds import METHODS, augmented, inputs, forecasts, memberships


def example():
    rng=np.random.default_rng(499)
    h=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(h),6))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    birth=rng.integers(2,size=len(h))
    y=rng.integers(2,size=len(h)//2)
    return z,birth,h,f,np.arange(len(h)),y


def test_augmentation_matches_recording_weighted_formula():
    z,b,h,f,ix,y=example()
    y[0]=1
    f[0]=9
    n=len(y)
    m=np.ones((n,1))
    v,g,event,group=augmented(z[:n],m,y,f[:n],(.5,1.,1.,2.))
    assert len(np.unique(group))==4*4 and np.all(g==1.)
    observed=np.mean([np.mean((v[group==k,-1]-event[group==k])**2) for k in np.unique(group)])
    expected=[]
    for odds in (.5,1.,1.,2.):
        s=z[:n,[3,5]].mean(1)
        p=expit(logit(s)+logit(z[:n,1])-logit(z[:n,0])+np.log(odds))
        for k in np.unique(f[:n]):
            wt=(f[:n]==k)*np.where(y,odds,1.)
            expected.append(np.average((p-y)**2,weights=wt))
    np.testing.assert_allclose(observed,np.mean(expected),atol=1.e-14,rtol=0.)


def test_offset_at_inference_and_scenarios():
    x=np.array([[.2,.3,.2,.1,.2,.5],[.2,.2,.4,.4,.1,.1],[0.,0.,0.,0.,0.,0.]])
    z=inputs(x)
    np.testing.assert_array_equal(z[:,:4],x[:,2:])
    np.testing.assert_allclose(inputs(x,2.)[0,4:],expit(logit(.3)+np.array([.5,1.])*(logit(.3)-logit(.2)+np.log(2))))
    np.testing.assert_allclose(inputs(x,2.)[1,5],expit(logit(.25)+np.log(2)))
    assert np.isfinite(z).all()


def test_manual_sum_and_zero_events():
    z,b,h,f,ix,y=example()
    y[:]=0
    p,stats=forecasts(z,b,h,f,y)
    assert p.shape==(54,11) and METHODS[-1]=='odds_joint'
    assert stats['maximum_gap']<1.e-6
    v=inputs(z[54:])
    s=z[54:,[3,5]].mean(1)
    w=stats['weights'][METHODS[-1]]
    np.testing.assert_allclose((memberships(b[54:],s/(s+z[54:,0]))@w*v).sum(1),p[:,-1],atol=1.e-12)
    np.testing.assert_allclose(p[:,1],p[:,0],atol=1.e-12)


def test_no_change_matches_direct_original_fit():
    from scripts.repeat_live_switch import learn
    z,b,h,f,ix,y=example()
    p,stats=forecasts(z,b,h,f,y)
    n=len(y)
    s=z[:,[3,5]].mean(1)
    group=memberships(b,s/(s+z[:,0]))
    a=y.sum()/(y.sum()+32.)
    center=np.array([0.,1.-a,0.,0.,a,0.])
    w,_=learn(inputs(z[:n]),group[:n],y,f[:n],center,.125)
    np.testing.assert_allclose(p[:,0],((group[n:]@w)*inputs(z[n:])).sum(1),atol=1.e-12,rtol=0.)


def test_isolation_and_permutations():
    z,b,h,f,ix,y=example()
    p,_=forecasts(z,b,h,f,y)
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],b[perm],h[perm],f[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-10,rtol=0.)
    z[-3:]=.25
    q,_=forecasts(z,b,h,f,y)
    np.testing.assert_allclose(q[:-3],p[:-3],atol=1.e-13,rtol=0.)


def test_refuse_future_labels_and_invalid_times():
    z,b,h,f,ix,y=example()
    with pytest.raises(ValueError):forecasts(z,b,h,f,np.r_[y,1])
    h[-2]=48
    with pytest.raises(ValueError):forecasts(z,b,h,f,y)


def test_scaled_solver_certificate_repeated_sources_and_known_solution():
    from scripts.repeat_live_odds import checked_fit
    # Twenty percent events, constant zero/one forecasts. Equal thirds by recording.
    z=np.tile([[0.,1.]],(15000,1))
    y=np.arange(len(z))%5==0
    field=np.arange(len(z))%3
    x=np.ones((len(z),1))
    w,gap=checked_fit(z,x,y,field,np.array([.5,.5]),1.)
    expected=(y.sum()+1.)/(len(y)+2.)
    np.testing.assert_allclose(w,[[1.-expected,expected]],atol=1.e-12,rtol=0.)
    assert gap<1.e-6
