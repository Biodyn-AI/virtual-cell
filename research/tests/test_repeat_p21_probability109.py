import numpy as np
from scipy.optimize import nnls

from repeat_p21_probability109 import forcing_fit, physical, empirical_errors, weights


def test_nonnegative_weighted_fit_matches_independent_nnls():
    rng=np.random.default_rng(42)
    driver=rng.uniform(size=15);weight=rng.uniform(.2,1,size=15)
    target=rng.normal(size=(11,15));a,b=forcing_fit(target,driver,weight)
    design=np.column_stack([np.ones(15),driver])*np.sqrt(weight[:,None])
    expected=[nnls(design,row*np.sqrt(weight))[0] for row in target]
    np.testing.assert_allclose(np.column_stack([a,b]),expected,atol=2e-12)
    a,b=forcing_fit(target,np.zeros(15),weight)
    np.testing.assert_allclose(a,np.maximum(0,np.average(target,axis=1,weights=weight)))
    np.testing.assert_equal(b,0.)


def test_physical_forecast_respects_constant_and_fluorescence_units():
    rng=np.random.default_rng(12)
    z=np.vstack([rng.normal(size=(4,16)).cumsum(1),np.ones(16)])
    driver=rng.uniform(size=(2,16))
    first=physical(z,driver);second=physical(3.2*z+8.,driver)
    for name in ('forced','flat'):
        np.testing.assert_allclose(first[name],second[name],atol=1e-10)
        np.testing.assert_allclose(first[name][-1],0.,atol=1e-12)


def test_residuals_ignore_held_labels_and_simplex_preserves_order():
    site=np.repeat([0,1,2],12);fold=np.tile(np.arange(12)%3,3);y=np.arange(36,dtype=float)
    q=empirical_errors(np.zeros((36,9)),y,site,fold)
    altered=y.copy();altered[site==2]=1e8
    np.testing.assert_allclose(q,empirical_errors(np.zeros((36,9)),altered,site,fold))
    altered[(fold==1)&(site<2)]=1e9
    check=empirical_errors(np.zeros((36,9)),altered,site,fold)
    np.testing.assert_allclose(q[(site<2)&(fold==1)],check[(site<2)&(fold==1)])
    cube=np.stack([q,q+100],axis=1)
    w=weights(cube[:24],y[:24],site[:24])
    assert abs(w.sum()-1)<1e-9 and w[0]>.95
