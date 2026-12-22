import numpy as np
import pytest
from scripts.repeat_five_cdf import GRID,METHODS,base_cdf,integral,interpolate,verify,forecasts


def example():
    rng=np.random.default_rng(508)
    y=rng.integers(0,8,(128,6))
    cuts=np.tile(np.array([0,1,1,4,8,15,32]),(6,1))
    p=rng.random((4,13,6,16))+.05
    for _ in range(25):
        p/=p.sum(3,keepdims=True)
        p/=16*p.mean(1,keepdims=True)
    q=rng.random((13,6,7))
    return y,p,cuts,q


def test_ties_and_empty_intervals():
    y,p,cuts,q=example()
    y[:]=0
    q[:]=np.array([.99,.60,.90,.70,.40,.30,.05])
    cdf=forecasts(y,p,cuts,q)
    assert cdf.shape==(12,13,6,len(GRID)-1) and len(METHODS)==len(set(METHODS))==12
    np.testing.assert_array_equal(cdf[0],1.)
    smooth=base_cdf(y)
    assert np.all(np.diff(smooth)>0.) and np.all(smooth[:,-1]<1.)
    for forecast in cdf[6:]:
        np.testing.assert_allclose(forecast[:,:,1],.25,atol=2.e-12)
        np.testing.assert_allclose(forecast[:,:,4],.30,atol=2.e-12)
    assert verify(cdf,y,p,cuts,q)<1.e-9


def test_ordinal_integral_and_empirical_identity():
    hits=np.eye(16)
    u=np.array([0.,.0625,.09375,1.])
    y=integral(hits,u)
    np.testing.assert_array_equal(y[:,0],0.)
    np.testing.assert_array_equal(y[:,3],1.)
    np.testing.assert_array_equal(y[:3,2],[1.,.5,0.])
    ref,p,cuts,q=example()
    scores=forecasts(ref,p,cuts,q)
    for f in scores[2:6]:
        np.testing.assert_allclose(f.mean(0),base_cdf(ref),atol=1.e-12)
    assert verify(scores,ref,p,cuts,q)<1.e-9
    scores[-1,0,1,0]+=.01
    with pytest.raises(AssertionError):verify(scores,ref,p,cuts,q)


def test_tied_anchors_and_extremes():
    y,p,cuts,q=example()
    y[:,2]=5000
    cuts[:]=1
    q[:]=0.
    q[0]=1.
    out=forecasts(y,p,cuts,q)
    assert out.min()>=0 and out.max()<=1 and np.diff(out,axis=-1).min()>=-1.e-13
    np.testing.assert_allclose(out[6:,0,:,1],0.,atol=1.e-14)
    np.testing.assert_allclose(out[6:,1:,:,1],1.,atol=1.e-14)
    assert verify(out,y,p,cuts,q)<1.e-9


def test_conditional_mass_by_hand():
    raw=np.array([[.25,.4,.7,.9]])
    v=interpolate(raw,np.array([1,3]),np.array([[.2,.95]]))
    np.testing.assert_allclose(v,[[.125,.2,.65,.95]],atol=1.e-14)


def test_malformed_inputs():
    y,p,cuts,q=example()
    for args in [(y[:127],p,cuts,q),(y,p*.7,cuts,q),(y,p,cuts[:,::-1],q),(y,p,cuts,q+2),
                 (y,p[:,:5],cuts,q),(y,p,np.full_like(cuts,2048),q)]:
        with pytest.raises(ValueError):forecasts(*args)


def test_extreme_reference_with_no_observed_zeros():
    y,p,cuts,q=example()
    y[:]=10000
    smooth=base_cdf(y)
    assert np.all(smooth[:,0]>0.) and np.all(smooth[:,-1]<1.)
    estimates=forecasts(y,p,cuts,q)
    assert verify(estimates,y,p,cuts,q)<1.e-9
