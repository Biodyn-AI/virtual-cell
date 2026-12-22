"""Synthetic checks for independently held donor contrasts and simplex medians."""
import numpy as np
import pytest
from scripts import systems_citrate_anchor as model


def test_symmetric_and_boundary_median():
    start = np.ones(6)/6
    direction = np.array([-.1,.1,0.,0.,0.,0.])
    weights = np.array([.5,.5])
    fit,gap = model.median(start,np.stack([direction,-direction]),weights,.03)
    np.testing.assert_allclose(fit,start,atol=1.e-9)
    assert gap<1.e-6
    outcome = np.array([1.2,-.04,-.04,-.04,-.04,-.04])
    fit,gap = model.median(start,np.stack([outcome-start]*2),weights,.03)
    np.testing.assert_allclose(fit,np.eye(6)[0],atol=1.e-7)
    assert gap<1.e-6


def test_scalar_transfer_excludes_own_slope():
    x = np.arange(5.)[:,None]
    r = np.array([7.,1.,2.,3.])[:,None]
    out = model.transfer(x,r,np.ones(4),np.arange(4),True)
    # First source is an outlier. Other three fit slope 1/(1+0.25).
    assert out.shape==(1,4,1)
    assert out[0,0,0]==pytest.approx(7.+4*.8)
    np.testing.assert_allclose(model.transfer(x*0,r,np.ones(4),np.arange(4),True)[0],r)


def test_donor_decomposition():
    values = np.array([[2.,4.],[4.,6.],[6.,8.]])
    centers = model.between(values,np.array([1,1,2]),np.array([.5,.25,.25]))
    np.testing.assert_allclose(centers,[[8/3,14/3],[8/3,14/3],[6.,8.]])


def test_held_mask_order_and_mass():
    rng = np.random.default_rng(945)
    d = np.repeat([3,5,7,9,13],2)
    held = d==7
    m = rng.uniform(.03,.4,len(held))
    nested = rng.dirichlet(np.ones(6),(len(d),6))*m[:,None,None]
    outer = nested.copy()
    nested[held] = np.nan
    y = rng.dirichlet(np.ones(6),len(d))*m[:,None]
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        model.fit(held,d,nested,outer,y)
    y[held] = np.nan
    pred,grad = model.fit(held,d,nested,outer,y)
    assert pred.shape==(8,2,6) and pred.min()>=0 and grad<1.e-5
    np.testing.assert_allclose(pred.sum(2),np.tile(m[held],(8,1)),atol=1.e-12)
    outer[~held] = np.nan
    other,_ = model.fit(held,d,nested,outer,y)
    np.testing.assert_array_equal(pred,other)
    nested[held] = 0.
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        model.fit(held,d,nested,outer,y)


def test_full_reference_roster():
    from scripts import systems_citrate_anchor_score as assessment
    assert assessment.REFERENCES==assessment.prior_test.REFERENCES+['transport939']
    assert model.NAMES[-1]=='anchor945' and len(set(model.NAMES))==8
    assert set(model.NAMES).isdisjoint(assessment.prior_test.model.NAMES)
