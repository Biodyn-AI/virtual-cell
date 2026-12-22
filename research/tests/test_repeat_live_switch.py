import numpy as np
import pytest
from scripts.repeat_live_switch import METHODS, memberships, learn, forecasts


def test_history_and_strength_corners():
    h=np.array([0,1,1])
    u=np.array([.5,.4,.7])
    np.testing.assert_allclose(memberships(h,u),[[.5,.5,0,0],[0,0,.6,.4],[0,0,.3,.7]])
    with pytest.raises(ValueError):
        memberships(np.array([1,-1,0]),u)


def test_constant_solution_with_balanced_recordings():
    # One row in the positive recording, three rows in the negative recording.
    z=np.tile([0.,1.],(4,1))
    w,error=learn(z,np.ones((4,1)),np.array([1,0,0,0]),np.array([1,2,2,2]),np.array([1.,0.]),1.)
    # 4*(p-.5)^2 + 2*p^2 + constant.
    np.testing.assert_allclose(w,[[2/3,1/3]],atol=1.e-10)
    assert error<1.e-6


def test_empty_region_reverts_to_prior_and_boundary_is_exact():
    z=np.tile([.2,.3,.4],(10,1))
    prior=np.array([.2,.5,.3])
    w,error=learn(z,np.tile([0.,1.],(10,1)),np.ones(10),np.arange(10),prior,.125)
    np.testing.assert_allclose(w,[prior,[0,0,1]],atol=1.e-10)
    assert error<1.e-6


def example():
    rng=np.random.default_rng(2026475)
    z=rng.uniform(.01,.5,(96,6))
    f=np.tile(np.repeat([0,1],4),12)
    hours=np.repeat(np.arange(24,48,2),8)
    birth=rng.integers(0,2,len(z))
    y=rng.integers(0,2,48)
    return z,f,hours,birth,y


def test_no_future_or_outcome_influence():
    z,f,t,h,y=example()
    p,info=forecasts(z,f,t,h,y)
    assert p.shape==(48,len(METHODS)) and info['maximum_gap']<1.e-6
    assert np.all(p>=z[48:].min(1)[:,None]-1.e-10)
    assert np.all(p<=z[48:].max(1)[:,None]+1.e-10)
    h[-8:]=1-h[-8:]
    z[-8:]=.25
    q,_=forecasts(z,f,t,h,y)
    np.testing.assert_array_equal(q[:-8],p[:-8])
    np.testing.assert_allclose(q[-8:],.25)


def test_alignment_is_mandatory():
    z,f,t,h,y=example()
    with pytest.raises(ValueError):
        forecasts(z,f,t,h,np.r_[y,1])
    z[0,2]=np.nan
    with pytest.raises(ValueError):
        forecasts(z,f,t,h,y)
