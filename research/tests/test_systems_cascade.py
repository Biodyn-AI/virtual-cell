import numpy as np
import pytest
from scipy.stats import multivariate_normal

from vhcell.systems_cascade import (conditional, estimate, fit_weights, kinetics, mixture, prior,
                                    shapes, GRID)


def test_constant_forcing_two_stage_filter_and_fast_bypass():
    history = np.array([[0,1,1],[300,1,1.]])
    delay = np.array([4.,39.,10.])
    half = np.array([32.,240.,10*np.log(2)])
    t = np.array([0,5,12,120,300])
    stocks = kinetics(history,t,delay,half,step=.25)
    assert stocks.shape==(3,5,9)
    for i,(a,b) in enumerate(zip(1/delay,np.log(2)/half)):
        solution = (1-(1+a*t)*np.exp(-a*t) if np.isclose(a,b)
                    else 1-(a*np.exp(-b*t)-b*np.exp(-a*t))/(a-b))
        np.testing.assert_allclose(stocks[i,:,0],solution,atol=5e-5)
        np.testing.assert_allclose(stocks[i,:,6],solution,atol=5e-5)
        expected = 1-np.exp(-np.log(2)*t/min(half[i],20))
        np.testing.assert_allclose(stocks[i,:,7],expected,atol=1e-14)
    assert np.max(abs(kinetics(history,t,delay,half)-stocks))<9e-4


def test_shape_covariance_and_simultaneous_clocks():
    driver = np.array([[0.,0.,0.],[12.,1.,1.5],[300.,.5,.1]])
    x = shapes(driver,np.r_[GRID,30],np.array([8.,20.]),np.array([150.,80.]))
    np.testing.assert_allclose(np.mean(x[:,:-1]**2,axis=1),1)
    np.testing.assert_array_equal(x[:,1],x[:,-1])
    for mode in ('cascade','smooth','synthesis'):
        k = prior(x,np.r_[GRID,30],mode)
        assert k.shape==(2,10,10) and np.linalg.eigvalsh(k).min()>-1e-11
    with pytest.raises(ValueError):
        kinetics(driver,GRID,np.array([-1.]),np.array([200.]))


def test_conditional_density_and_means_against_independent_gaussian():
    random = np.random.default_rng(576)
    features = random.normal(size=(5,6,3))
    kernel = features@features.transpose(0,2,1)
    y = random.normal(size=(5,4))
    y[0,1] = y[1,2] = np.nan
    y[3] = np.nan
    error = np.tile(.2*np.eye(4)+.04,(5,1,1))
    experiment = np.array([0,0,1,2])
    score,pred = conditional(y,error,kernel,experiment,.8,.55)
    for i,row in enumerate(y):
        keep = np.isfinite(row)
        if not keep.any():
            assert score[i]==0 and not pred[i].any()
            continue
        same = np.equal.outer(experiment,experiment)
        cov = error[i]+.64*kernel[i,:4,:4]*(.55+.45*same)
        observed = cov[np.ix_(keep,keep)]
        expected = multivariate_normal.logpdf(row[keep],cov=observed)
        np.testing.assert_allclose(score[i],expected)
        effect = kernel[i,4:,:4][:,keep]*.64*.55
        np.testing.assert_allclose(pred[i],effect@np.linalg.solve(observed,row[keep]))
    assert not conditional(y,error,kernel,experiment,.8,0.)[1].any()


def test_cross_fitted_frequencies_and_discrete_median():
    likelihood = np.array([[4.,0.],[3.,5.],[-4.,8.],[2.,-3.]])
    weights = fit_weights(likelihood)
    assert weights.shape==(4,2)
    order = np.random.default_rng(621).permutation(4)
    for j in (0,1):
        a,b = order[j::2],order[1-j::2]
        p = np.array([.5,.5])
        for _ in range(40):
            f = np.exp(likelihood[b])*p
            p = (1.+(f/f.sum(1,keepdims=True)).sum(0))/4
        np.testing.assert_allclose(weights[a],np.tile(p,(2,1)))
    predictions = np.array([[[1.,5.],[0.,-2.]],[[4.,1.],[2.,3.]]])
    median,mean = mixture(predictions,np.array([[.5,.5],[.6,.4]]))
    np.testing.assert_array_equal(median,[[0.,-2.],[4.,1.]])
    np.testing.assert_allclose(mean,[[.5,1.5],[3.2,1.8]])


def test_missing_genes_and_no_change_remain_at_rest():
    n = 7
    y = np.zeros((n,3))
    y[0] = np.nan
    error = np.tile(.2*np.eye(3),(n,1,1))
    kernel = np.ones((n,5,5))
    median,mean = estimate(y,error,kernel,np.arange(3))
    assert median.shape==mean.shape==(7,2)
    assert not median.any() and not mean.any()
