import numpy as np
import pytest
from scipy.optimize import brentq
from scripts.repeat_five_cdf import base_cdf,integral
from scripts.repeat_five_shift import features,fit,levels,forecasts,METHODS,verify


def example():
    rng=np.random.default_rng(517)
    x=rng.integers(10,size=(128,5))
    q=rng.integers(12,size=(45,5))
    y=rng.integers(60,size=(128,6))
    y[0,0]=5000
    p=rng.dirichlet(np.ones(16),size=(len(q),6))
    fixed=p.copy()
    for _ in range(32):
        fixed/=fixed.mean(0)
        fixed/=fixed.sum(2,keepdims=True)
    return x,q,y,fixed,p


def test_pooled_standardization_and_constant_markers():
    x,q,*_=example()
    x[:,1]=q[:,1]=1
    r,s=features(x,q)
    z=np.log1p(np.vstack([x,q]))
    z=np.clip((z-z.mean(0))/np.maximum(.25,z.std(0)),-3,3)
    expected=np.column_stack([z,(np.vstack([x,q])>0),
                               *[z[:,i]*z[:,j] for i in range(5) for j in range(i+1,5)]])
    expected=(expected-expected.mean(0))/np.maximum(.25,expected.std(0))
    assert r.shape==(128,20) and s.shape==(45,20)
    np.testing.assert_allclose(np.vstack([r,s]),expected,atol=2.e-14)
    assert np.all(r[:,1]==0.)


def test_two_support_points_have_scalar_solution():
    r=np.array([[-1.],[1.]])
    q=np.array([[1.],[1.],[0.]])
    w,stats=fit(r,q,.5)
    root=brentq(lambda z:np.tanh(z)+.5*z-2/3,0.,2.)
    np.testing.assert_allclose(w,[1-np.tanh(root),1+np.tanh(root)],rtol=0.,atol=1.e-8)
    assert stats['after']<stats['before'] and stats['gap']<1.e-8
    assert 1<stats['effective']<2


def test_equal_means_and_rescaled_order():
    x,q,*_=example()
    a,b=features(x,q)
    np.testing.assert_allclose(fit(a,a,.5)[0],1.,atol=1.e-14)
    first,info=fit(a,b,.5)
    rev,_=fit(a[::-1],b[::-1],.5)
    np.testing.assert_allclose(rev[::-1],first,atol=1.e-8,rtol=0.)
    assert info['effective']<=128+1.e-11 and min(first)>0 and abs(first.mean()-1)<1.e-13


def test_weighted_levels_agree_with_duplication_and_ties():
    _,_,y,_,_=example()
    y[:,2]=0
    w=np.tile([0,2,1,1],32)
    np.testing.assert_allclose(levels(y,w),base_cdf(np.repeat(y,w,axis=0)),atol=1.e-13)
    for bad in (w[:-1],-w,2*w):
        with pytest.raises(ValueError):
            levels(y,bad)


def test_forecast_recovers_marginal_and_checks_all_controls():
    x,q,y,p,u=example()
    predictions,info=forecasts(x,q,y,p,u)
    assert predictions.shape==(8,len(q),6,64) and METHODS[-1]=='shift_joint'
    r,s=features(x,q)
    w,_=fit(r,s,.5)
    np.testing.assert_allclose(predictions[-1].mean(0),levels(y,w),atol=1.e-11)
    assert info['gap']<1.e-9 and info['joint']['effective']<128
    assert np.max(abs(predictions[-1]-predictions[-2]))>1.e-3
    with pytest.raises(ArithmeticError):
        verify(predictions[-1,::-1],p,y,w)


def test_uniform_weights_recover_old_and_target_order():
    x,q,y,p,u=example()
    x[:]=2
    q[:]=2
    predictions,info=forecasts(x,q,y,p,u)
    for j in range(6):
        old=integral(p[:,j],base_cdf(y)[j])
        np.testing.assert_allclose(predictions[-1,:,j],old,atol=1.e-12)
    assert abs(info['joint']['effective']-128)<1.e-10
    with pytest.raises(ValueError):
        forecasts(x,q,y,p*2,u)
    with pytest.raises(ValueError):
        forecasts(x,-q,y,p,u)
