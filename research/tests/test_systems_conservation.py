import numpy as np
import pytest
from scipy.stats import multivariate_normal

from vhcell.systems_conservation import (basis, likelihood, fit, scheme, CENTER, AT, OUT, SIGNALS)


def test_likelihood_analytic_integral_and_conditional_mean():
    x = np.arange(1.,7.)[None,None,:]/4
    y = np.array([[.4,.7,-.4,-.5,.4,.8]])
    v = np.array([.3])
    s = np.array([.8])
    ratio,mu = likelihood(x,y,v,s,False)
    eye = np.eye(6)*v[0]
    cov = eye+s[0]**2*x[0].T@x[0]
    truth = multivariate_normal.logpdf(y[0],cov=cov)-multivariate_normal.logpdf(y[0],cov=eye)
    np.testing.assert_allclose(ratio.item(),truth)
    np.testing.assert_allclose(mu.item(),s[0]**2*x[0,0]@np.linalg.solve(cov,y[0]))


def test_projected_control_removes_arbitrary_shared_log2_offsets():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(6,4,21))
    y = rng.normal(size=(6,21))
    offsets = rng.normal(size=(6,1))
    v = np.ones(6)
    ref = likelihood(x,y,v,CENTER,True)
    obs = likelihood(x+offsets[:,None],y+offsets,v,CENTER,True)
    for a,b in zip(ref,obs):
        np.testing.assert_allclose(a,b,atol=1e-12)


def driver():
    return np.array([[0,0,0],[15,1,1],[90,1,2]])


def test_causal_rates_and_distinct_turnover():
    b = basis(driver(),np.array([5,5]),np.array([1.,40]),np.array([100.,240.]))
    assert b.shape==(2,4,91)
    assert np.all(b>=0) and np.all(b[:,:,0]==0)
    np.testing.assert_allclose(b.max(2),1.)
    assert b[0,0,30]>b[1,0,30]
    with pytest.raises(ValueError):
        basis(driver(),np.array([5,-1]),np.array([1.,40]),np.array([100.,240.]))


def test_source_recovers_positive_and_negative_curves_and_rejects_flat():
    b = basis(driver(),np.full(4,5),np.full(4,5),np.full(4,100))
    y = np.tile(b[:,0,AT][:,None,:],(1,3,1))*np.array([1.,-1.,0.,0.])[:,None,None]
    pred,weights,activity = fit(y,b)
    assert np.isclose(weights.sum(),1.) and weights.shape==(49,)
    assert pred.shape==(4,3,len(OUT))
    assert np.all(pred[:,:,0]==0)
    assert pred[0,-1,-1]>.8 and activity[0]>.95
    np.testing.assert_allclose(pred[0],-pred[1])
    np.testing.assert_array_equal(pred[2:],0.)


def test_only_measured_genes_move_and_strict_cannot_use_unfiltered_targets():
    raw = np.random.default_rng(2).normal(size=(42,3,7))
    raw[-1] = np.nan
    strict = raw.copy()
    strict[10:] = np.nan
    rates = np.tile([5.,10.,240.,.5],(42,1))
    pred,diag = scheme(raw,strict,driver(),rates)
    assert len(pred)==len(SIGNALS)==len(set(SIGNALS))
    for k in SIGNALS:
        assert np.isfinite(pred[k]).all() and pred[k].shape==(42,len(OUT))
        assert np.all(pred[k][:,0]==0) and np.all(pred[k][-1]==0)
    assert np.all(pred['strict'][10:]==0)
    np.testing.assert_allclose(pred['conserved'],pred['no_gate'])
    np.testing.assert_allclose(pred['conserved'],pred['neutral'])
    np.testing.assert_allclose(pred['conserved'],-pred['reverse'])
    assert diag['measured']==41 and diag['strict']==10
    raw[3,1,1] = np.nan
    with pytest.raises(ValueError):
        scheme(raw,strict,driver(),rates)
