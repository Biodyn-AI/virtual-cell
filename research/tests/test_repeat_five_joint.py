import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from scripts.repeat_five_joint import (
    METHODS, fit, fits, mapped, moments, posterior, predict_direct, update)


def test_tie_moments_and_step_integral_agree_with_quadrature():
    y = np.array([4,4,0,2,2,4,0,1])
    mean,var,cuts,mid = moments(y)
    np.testing.assert_allclose(mid,[.125,.3125,.5,.8125])
    bounds = np.r_[-np.inf,cuts,np.inf]
    expectation = 0.
    for j,k in enumerate(np.unique(y)):
        lo,hi = bounds[j:j+2]
        mass = (y==k).mean()
        first,second = [quad(lambda z:z**p*norm.pdf(z),lo,hi)[0]/mass for p in (1,2)]
        np.testing.assert_allclose(mean[y==k],first,atol=1.e-12)
        np.testing.assert_allclose(var[y==k],second-first**2,atol=1.e-12)
        expectation += mid[j]*quad(lambda z:norm.pdf(z,.5,.7),lo,hi)[0]
    value = mapped(np.array([[.5]]),np.array([.49]),cuts,mid)
    np.testing.assert_allclose(value,expectation,atol=1.e-12)
    np.testing.assert_allclose(mapped(np.zeros((2,3)),np.ones(3),cuts,mid),.5,atol=1.e-12)
    m,v,t,f = moments(np.zeros(128))
    assert np.all(m==0) and np.all(v==1) and not len(t)
    assert np.all(mapped(np.zeros((2,3)),np.ones(3),t,f)==.5)


def test_joint_updates_and_posterior_by_independent_densities():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(22,5))
    y = rng.normal(size=(14,6))
    v = rng.random(y.shape)
    p = rng.dirichlet([1.,1.,1.],size=len(x))
    people = np.arange(len(x))%2
    params = update(x,people,y,v,p)
    mix,center,cov,b,noise = params
    weights = np.empty_like(p)
    for k in range(3):
        q = np.c_[np.ones(14),x[:14]]
        root = np.sqrt(p[:14,k,None])
        coef = np.linalg.lstsq(np.vstack([root*q,np.sqrt(8)*np.eye(6)]),
                               np.vstack([root*y,np.zeros((6,6))]),rcond=None)[0]
        np.testing.assert_allclose(b[k],coef,atol=2.e-15)
        density = multivariate_normal.pdf(x,mean=center[k],cov=cov[k])
        weights[:,k] = density*mix[people,k]
        for j in range(len(y)):
            adjustment = np.trace(np.linalg.solve(noise[k],np.diag(v[j])))
            weights[j,k] *= np.exp(-.5*adjustment)*multivariate_normal.pdf(
                y[j],mean=q[j]@coef,cov=noise[k])
    np.testing.assert_allclose(posterior(x,people,params,y,v),weights/weights.sum(1,keepdims=True),
                               atol=2.e-14,rtol=0.)


def test_fit_without_query_rows_and_permutation_equivariance():
    rng = np.random.default_rng(49)
    x = rng.normal(size=(93,5))
    y = rng.normal(size=(46,6))
    v = rng.uniform(size=y.shape)
    people = np.arange(len(x))%2
    a = fit(x,people,y,v,steps=4,supervised=True)
    b = fit(np.vstack((x[:46],x[46:]+8)),people,y,v,steps=4,supervised=True)
    for u,w in zip(a,b,strict=True):
        np.testing.assert_array_equal(u,w)
    order = np.r_[rng.permutation(46),46+rng.permutation(len(x)-46)]
    a = fit(x,people,y,v,steps=4)
    b = fit(x[order],people[order],y[order[:46]],v[order[:46]],steps=4)
    for u,w in zip(a,b,strict=True):
        np.testing.assert_allclose(u,w,atol=3.e-12,rtol=0.)


def test_all_direct_forecasts_on_constant_and_unequal_panels():
    rng = np.random.default_rng(418)
    people = [np.ones((136,5)),rng.integers(10,size=(141,5))]
    measured = rng.integers(5,size=(2,128,6))
    measured[:,:,2] = 0
    forecasts,info = predict_direct(people,measured,steps=2)
    assert tuple(forecasts)==METHODS[:7] and len(info)==6
    for u,w in forecasts.values():
        np.testing.assert_allclose(u,.5,atol=1.e-12)
        np.testing.assert_allclose(w.mean(0),.5,atol=1.e-12)
        assert w.shape==(13,6) and 0<=w.min()<=w.max()<=1
    np.testing.assert_allclose(forecasts[METHODS[0]][1][:,2],.5,atol=1.e-12)


def test_outer_calibration_uses_one_addition_and_excludes_all_held_statistics():
    rng = np.random.default_rng(32)
    rows = rng.normal(size=(4,153,101))
    grams = dict(zip('abcd',rows.transpose(0,2,1)@rows,strict=True))
    original = fits(grams,'c')
    grams['c'][:] = np.nan
    altered = fits(grams,'c')
    assert tuple(original)==METHODS[7:] and len(METHODS)==14
    for (name,w),k in zip(original.items(),[94,95,96,97,98,99,93],strict=True):
        np.testing.assert_array_equal(np.flatnonzero(w),np.r_[:93,k])
        np.testing.assert_array_equal(w,altered[name])
