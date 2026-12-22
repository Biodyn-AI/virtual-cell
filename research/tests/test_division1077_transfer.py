import numpy as np
from scripts import division1077_transfer as t


def test_frozen_source_stationary_gradient_and_shapes():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(520,14))
    phi = t.design(x,False)
    assert phi.shape==(520,120)
    assert t.design(x,True).shape==(520,15)
    y = (rng.random(520)<.12).astype(float)
    beta = t.logistic(phi,y)
    assert np.max(abs(phi.T@(t.expit(phi@beta)-y)+np.r_[.1,np.full(119,16.)]*beta))<1.e-7


def test_projection_and_fit_use_only_the_pilot():
    n = 25
    rng = np.random.default_rng(1077)
    r = rng.uniform(.01,.45,35)
    birth = rng.integers(2,size=35)
    marker = rng.normal(size=35)
    u,c = t.features(r,birth,marker,n,True)
    marker[n:] += 100
    v,d = t.features(r,birth,marker,n,True)
    np.testing.assert_array_equal(u[:n],v[:n])
    np.testing.assert_array_equal(c,d)
    assert not np.array_equal(u[n:],v[n:])


def test_brier_step_matches_stacked_least_squares():
    x = np.arange(60.).reshape(20,3)/50
    r = np.linspace(.001,.9,20)
    y = (np.arange(20)%4==0).astype(float)
    a,b = t.system(x,r,y,False)
    coef = np.linalg.solve(a+8*np.eye(3),b)
    z = x*(r*(1-r))[:,None]
    expected = np.linalg.lstsq(np.vstack([z,np.sqrt(8)*np.eye(3)]),np.r_[y-r,np.zeros(3)],rcond=None)[0]
    np.testing.assert_allclose(coef,expected)
