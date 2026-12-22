"""Small, independent tests for mixture conditioning and feature ordering."""
import numpy as np
from scipy.special import ndtr
import pytest

from scripts import repeat_viability_pattern as model


def sample():
    rng = np.random.default_rng(42)
    x = rng.uniform(10.,110.,(8,2,3))
    b = rng.uniform(5.,95.,(8,3,3))
    y = b + rng.normal(0.,8.,(8,3,3))
    y[0,0,1] = 100.
    h = np.repeat([0.,1.],4)
    d = y.reshape(8,9)[:,[0,2,6,8]]
    return x,b,y,h,d


def test_packing_order_and_identical_targets():
    x,b,y,h,d = sample()
    z = model.design(x,b,d,h)
    assert z.shape == (16,24)
    np.testing.assert_array_equal(z[8,:6], x[0,::-1].ravel())
    np.testing.assert_array_equal(z[8,6:10], d[0,[0,2,1,3]])
    np.testing.assert_array_equal(z[8,10:19], b[0].T.ravel())
    np.testing.assert_allclose(z[8,19:23], (y[0]-b[0]).T.ravel()[[0,2,6,8]])
    z2 = model.design(x,b,d,h)
    y[:,1,:] = np.nan
    np.testing.assert_array_equal(z,z2)
    with pytest.raises(ValueError):
        model.design(x,b,y,h)


def test_gaussian_reference_condition():
    # Identical single readings make effect distances zero everywhere.
    x = np.full((1,2,3),80.)
    b = np.full((1,3,3),64.)
    d = np.array([[60.,71.,66.,68.]])
    h = np.zeros(1)
    w,mean,var = model.posterior(x,b,d,h,np.zeros(6),'single')
    ij = np.indices((3,3)).reshape(2,9).T
    r = np.linalg.norm(ij[:,None]-ij[None],axis=-1)/1.5
    k = 64.*(1+r)*np.exp(-r)+np.eye(9)*5.5**2
    m = [1,3,4,5,7]
    o = [0,2,6,8]
    inv = np.linalg.inv(k[np.ix_(o,o)])
    cross = k[np.ix_(m,o)]
    np.testing.assert_array_equal(w,[[1.]])
    np.testing.assert_allclose(mean[0,0],cross@inv@(d[0]-64.),atol=1.e-9)
    np.testing.assert_allclose(var[0,0],np.diag(k[np.ix_(m,m)]-cross@inv@cross.T),atol=1.e-9)


def test_response_posterior_and_inversion():
    x,b,y,h,d = sample()
    w,mean,var = model.posterior(x,b,d,h,np.zeros(6),'pattern_median')
    assert w.shape == (8,15) and mean.shape == var.shape == (8,15,5)
    np.testing.assert_allclose(w.sum(1),1.)
    assert (var>0.).all()
    median = model.median(w,mean,var)
    np.testing.assert_allclose((w[:,:,None]*ndtr((median[:,None]-mean)/np.sqrt(var))).sum(1),
                                .5,atol=1.e-10)
    d0 = b.reshape(8,9)[:,[0,2,6,8]]
    nominal = model.posterior(x,b,d0,h,np.zeros(6),'pattern_median')[0]
    d0[:,0] += 60.
    altered = model.posterior(x,b,d0,h,np.zeros(6),'pattern_median')[0]
    assert (altered[:,1::5].sum(1)>nominal[:,1::5].sum(1)).all()


def test_transpose_and_no_mixing_between_queries():
    x,b,y,h,d = sample()
    for mode in model.MODES:
        t = np.linspace(-.4,.4,6)
        v = model.predict(x,b,d,h,t,mode)
        r = model.predict(x[:,::-1],b.transpose(0,2,1),d[:,[0,2,1,3]],h,t,mode)
        np.testing.assert_allclose(v,r[:,[1,0,2,4,3]],atol=1.e-9,rtol=0.)
        np.testing.assert_allclose(v[:1],model.predict(x[:1],b[:1],d[:1],h[:1],t,mode),
                                   atol=1.e-9,rtol=0.)


def test_conditional_derivative():
    x,b,y,h,d = sample()
    for mode in ['pattern_median','uncensored','scale','noise','single']:
        loss = model.objective(x,b,y,h,np.arange(8)//2,mode)
        t = np.linspace(-.1,.1,6)
        _,g = loss(t)
        numerical = [(loss(t+step)[0]-loss(t-step)[0])/2.e-5 for step in np.eye(6)*1.e-5]
        np.testing.assert_allclose(g,numerical,atol=1.e-7,rtol=0.)
