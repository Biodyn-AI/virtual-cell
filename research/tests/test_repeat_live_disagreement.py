import numpy as np
import pytest
from scipy.special import expit,logit
from scripts.repeat_live_disagreement import METHODS, members, inputs, forecasts


def example():
    rng=np.random.default_rng(493)
    h=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(h),6))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    birth=rng.integers(2,size=len(h))
    y=rng.integers(2,size=len(h)//2)
    return z,birth,h,f,np.arange(len(h)),y


def test_sign_and_birth():
    b=np.array([0,0,1,1,1])
    d=np.array([-1.,.25,.25,-.25,0.])
    np.testing.assert_array_equal(members(b,d),
        [[1,0,0,0,0,0],[0,.75,.25,0,0,0],[0,0,0,0,.75,.25],
         [0,0,0,.25,.75,0],[0,0,0,0,1,0]])


def test_offset_and_direction():
    x=np.array([[.2,.3,.2,.1,.2,.5],[.2,.2,.4,.4,.1,.1],[0.,0.,0.,0.,0.,0.]])
    z,d,tag=inputs(x)
    np.testing.assert_array_equal(z[:,:4],x[:,2:])
    np.testing.assert_allclose(z[0,4:],expit(logit(.3)+np.array([.5,1.])*(logit(.3)-logit(.2))))
    np.testing.assert_array_equal(tag,[2,0,2])
    np.testing.assert_allclose(d,[.2/.50001,-.3/.50001,0.])


def test_manual_sum_and_zero_events():
    z,b,h,f,ix,y=example()
    y[:]=0
    p,stats=forecasts(z,b,h,f,ix,y)
    assert p.shape==(54,11) and METHODS[-1]=='disagreement_joint'
    assert stats['maximum_gap']<1.e-6
    v,d,_=inputs(z[54:])
    w=stats['weights'][METHODS[-1]]
    np.testing.assert_allclose((members(b[54:],d)@w*v).sum(1),p[:,-1],atol=1.e-12)


def test_isolation_and_permutations():
    z,b,h,f,ix,y=example()
    p,_=forecasts(z,b,h,f,ix,y)
    perm=np.r_[np.arange(54)[::-1],np.arange(54,108)[::-1]]
    q,_=forecasts(z[perm],b[perm],h[perm],f[perm],ix[perm],y[::-1])
    np.testing.assert_allclose(q,p[::-1],atol=1.e-10,rtol=0.)
    z[-3:]=.25
    q,_=forecasts(z,b,h,f,ix,y)
    np.testing.assert_allclose(q[:-3],p[:-3],atol=1.e-13,rtol=0.)


def test_refuse_future_labels_and_invalid_times():
    z,b,h,f,ix,y=example()
    with pytest.raises(ValueError):forecasts(z,b,h,f,ix,np.r_[y,1])
    h[-2]=48
    with pytest.raises(ValueError):forecasts(z,b,h,f,ix,y)
