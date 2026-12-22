import numpy as np
import pytest

from scripts.repeat_surface_score import GRID, WIDTHS
from scripts.repeat_panel_shape import design, fit, moments, predict, METHODS


def fixture(seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.random((50,8,64)),2),rng.integers(0,2000,8)


def test_weighted_products_and_forecast_errors():
    cdf,y = fixture(301)
    marker = 17
    g = moments(cdf,y,marker)
    assert g.shape==(103,103)
    truth = y[:,None]<=GRID[:-1]
    direct = (((cdf-truth)**2)@WIDTHS).mean(1)
    np.testing.assert_allclose(g[-1,-1],direct[marker],atol=2.e-15)
    recovered = g[-1,-1]+g.diagonal()[:49]-2*g[:49,-1]
    np.testing.assert_allclose(recovered,np.delete(direct,marker),atol=2.e-15)
    with pytest.raises(ValueError):
        moments(cdf[:-1],y,marker)


def test_shape_columns_and_no_unpaired_offsets():
    cdf,_ = fixture(25)
    b = cdf[2]
    x = design(cdf,2)
    assert x.shape==(102,len(b),64)
    t = 2*b-1
    np.testing.assert_array_equal(x[2],cdf[3]-b)
    np.testing.assert_array_equal(x[49:98],x[:49]*t)
    np.testing.assert_allclose(x[-4],b*(1-b))
    np.testing.assert_allclose(x[-1],b*(1-b)*t*(2*np.log1p(GRID[:-1])/np.log(2049)-1))


def test_equal_site_weights_exclusion_and_augmented_fit():
    systems = {}
    blocks = []
    for k in range(4):
        rows = []
        for j in range(7):
            cdf,y = fixture(k*7+j)
            rows.append(moments(cdf,y,2))
            if k!=1:
                b = cdf[2]
                z = (y[:,None]<=GRID[:-1])-b
                raw = np.concatenate([design(cdf,2),z[None]])
                scale = np.sqrt((.25/7+.75*(j==2))*WIDTHS/(3*len(b)))
                blocks.append((raw*scale).reshape(len(raw),-1).T)
        systems[k] = np.stack(rows)
    coefficients = fit(systems,1)
    systems[1].fill(np.nan)
    np.testing.assert_array_equal(fit(systems,1),coefficients)
    assert coefficients.shape==(7,len(METHODS),102)
    direct = np.vstack(blocks)
    penalty = .025*np.maximum(1.e-6,(direct[:,:49]**2).sum(0)).mean()
    reg = np.sqrt(penalty)*np.diag([1.]*49+[2.]*53)
    expected = np.linalg.lstsq(np.vstack((direct[:,:-1],reg)),
                               np.r_[direct[:,-1],np.zeros(102)],rcond=None)[0]
    np.testing.assert_allclose(coefficients[2,-1],expected,atol=1.e-11,rtol=0.)
    assert np.all(coefficients[:,0,49:]==0) and np.all(coefficients[:,1,98:]==0)
    assert np.all(coefficients[:,2,49:98]==0)
    np.testing.assert_array_equal(coefficients[:,-1],coefficients[:,-2])
    np.testing.assert_array_equal(coefficients[:,3],np.tile(coefficients[0,3],(7,1)))
    with pytest.raises(ValueError):
        fit(systems,9)


def test_projection_order_and_interaction_rotation():
    cdf,y = fixture(4)
    weights = np.random.default_rng(42).normal(size=(8,102))
    weights[-2] = weights[-1]
    estimates,raw,parts = predict(cdf,4,weights)
    assert estimates.shape==(8,len(y),64) and parts.shape==(3,len(y),64)
    np.testing.assert_allclose(raw[-1]-cdf[4],parts.sum(0),atol=1.e-13)
    assert estimates.min()>=0 and estimates.max()<=1 and np.diff(estimates).min()>=0
    target = y[:,None]<=GRID[:-1]
    assert np.all(((raw-target)**2-(estimates-target)**2)@WIDTHS>=-1.e-12)
    reverse = predict(cdf[:,::-1],4,weights)[0]
    np.testing.assert_allclose(estimates[-1],reverse[-1,::-1],atol=1.e-13)
    x = design(cdf,4)
    expected = (x[:49]*np.roll(2*cdf[4]-1,1,axis=0)) * weights[-1,49:98,None,None]
    np.testing.assert_allclose(raw[-2],cdf[4]+parts[0]+parts[2]+expected.sum(0),atol=1.e-13)
    assert abs(raw[-1]-raw[-2]).max()>1.e-6
