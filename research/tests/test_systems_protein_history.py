"""Synthetic tests of history likelihoods, physiology and training-only transfer."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal
import pytest

from vhcell import systems_protein_history as fit


def test_posterior_matches_full_gaussian_mixture():
    half = np.array([4.,1.5])
    times = np.array([3.,24.])
    y = np.array([[.15,-.4],[.2,.9]])
    noise = np.array([[.09,.02],[.02,.04]])
    got = fit.posterior(y,times,half,noise,steps=0)
    for i,h in enumerate(half):
        s = 1.-np.exp(-np.log(2.)/h*np.maximum(times[:,None]-[0.,6.,12.],0))
        paths = np.column_stack((s,s[:,0]-s[:,1],s[:,0]-2*s[:,1]))
        coeff = np.array([[1,0,0],[0,1,0],[0,0,1],[1,-1,0],[1,-2,0]])
        p = [multivariate_normal.pdf(y[i],cov=noise)]
        means = [np.zeros(3)]
        for col,e in zip(paths.T,coeff):
            for sd in [.2,.75,2.]:
                full = noise + sd**2*np.outer(col,col)
                p.append(multivariate_normal.pdf(y[i],cov=full))
                means.append(e*sd**2*(col @ np.linalg.solve(full,y[i])))
        np.testing.assert_allclose(got[i],np.average(means,axis=0,weights=p),atol=2e-13)


def test_missing_clock_is_removed_not_filled():
    y = np.array([[np.nan,.5],[1.,.25],[np.nan,np.nan]])
    h = np.full(3,4.)
    got = fit.posterior(y,np.array([1.,24.]),h,np.eye(2),steps=0)
    one = fit.posterior(y[:1,1:],np.array([24.]),h[:1],np.eye(1),steps=0)
    np.testing.assert_allclose(got[0],one[0],atol=1e-14)
    assert not got[2].any()


def test_two_stage_and_piecewise_convolution_by_quadrature():
    coeff = np.array([[.5,-.75,.3]]*4)
    h = np.array([4.,12.,12.,24.])
    protein = np.array([12.,12.,12.0000001,6.])
    got = fit.convolve(coeff,h,protein,lag=2.)
    times = np.array([4.,7.,24.])
    y = np.array([[.2,np.nan,.6],[.7,1.,-.3],[np.nan,np.nan,1.],[0.,0.,0.]])
    linear = fit.piecewise(y,times,protein)
    for i in range(len(h)):
        good = np.isfinite(y[i])
        k = np.log(2.)/protein[i]
        a = np.log(2.)/h[i]
        def weight(t):
            return k*np.exp(-k*(24.-t))
        def curve(t):
            return coeff[i]@(1.-np.exp(-a*np.maximum(t-2.-np.array([0.,6.,12.]),0)))
        def interp(t):
            return np.interp(t,np.r_[0.,times[good]],np.r_[0.,y[i,good]])
        assert got[i]==pytest.approx(quad(lambda t: weight(t)*curve(t),0,24,points=[2.,8.,14.])[0],abs=1e-10)
        assert linear[i]==pytest.approx(quad(lambda t: weight(t)*interp(t),0,24,points=times)[0],abs=1e-10)


def test_shuffle_preserves_endpoint_and_strata():
    values = np.column_stack((np.arange(100.),np.repeat(np.arange(10.),10)))
    rng = np.random.default_rng(42)
    ref = rng.random(100)>.5
    new = fit.scramble(values,ref)
    j = new[:,0].astype(int)
    np.testing.assert_array_equal(values[:,1],new[:,1])
    np.testing.assert_array_equal(ref[j],ref)
    np.testing.assert_array_equal(values[j],new)
    assert np.any(j!=np.arange(100))


def test_donor_calibration_and_block_separation():
    rng = np.random.default_rng(43)
    n = 120
    x = rng.normal(size=(2,n,4))*.1
    mask = rng.random((2,n))>.2
    z = rng.normal(size=n)
    y = x[:,:,0]+.18*x[:,:,1]+.045*z
    y[~mask] = np.nan
    test = rng.normal(size=(n,4))*.1
    blocks = np.arange(n)%5
    baseline = fit.predict(x,y,mask,blocks,test)
    flip = fit.predict(x[::-1],y[::-1],mask[::-1],blocks,test)
    for k in ("history","no_match"):
        np.testing.assert_allclose(baseline[k],flip[k],atol=1e-12)
    assert baseline["v"]>0
    key = 2
    before = fit.outside(x,y,mask,blocks)
    y[:,blocks==key] += 5.
    after = fit.outside(x,y,mask,blocks)
    np.testing.assert_allclose(before[:,blocks==key],after[:,blocks==key])
    masked = fit.predict(x,np.where(mask,y,1e9),mask,blocks,test)
    np.testing.assert_allclose(masked["history"],fit.predict(x,y,mask,blocks,test)["history"])


def test_no_shared_genes_and_constant_reference_stay_finite():
    y = np.zeros((2,20))
    mask = np.array([np.arange(20)<10,np.arange(20)>=10])
    got = fit.predict(np.zeros((2,20,2)),y,mask,np.arange(20)%5,np.zeros((20,2)))
    assert not got["history"].any() and got["v"]==0.
    m = fit.paths(np.zeros((20,2)),np.array([4.,24.]),np.ones(20,bool),np.full(20,4.),
                  np.full(20,24.),shared=True)
    assert all(not x.any() for x in m.values())
