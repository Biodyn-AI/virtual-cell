import numpy as np
from scripts import trajectory1053_issue as fit


def test_transfer_excludes_both_related_series():
    assert fit.sources('Weizmann')==['GSE69822','GSE14987']
    assert fit.sources('Kiselev')==['GSE33538','GSE53405','GSE14987']
    with np.testing.assert_raises(ValueError):
        fit.sources('Wolfer')


def test_single_class_matches_scalar_conditioning_and_missing_data():
    y = np.array([[1.],[-1.],[np.nan]])
    estimate,w = fit.infer(y,[60.],[0],[.3],[60.],classes=[(.5,.8,1.)])
    v = (.5*(1-np.exp(-60/22)))**2
    np.testing.assert_allclose(estimate[:,0],[v/(v+.09),-v/(v+.09),0.])
    np.testing.assert_array_equal(w,[1.])


def test_likelihood_invariant_to_order_and_conserves_probability():
    rng = np.random.default_rng(42)
    y = rng.normal(size=(310,4))
    y[::3,0] = np.nan
    y[:3] = np.nan
    a = [np.array(x) for x in [[15,40,120,120],[1,1,1,0],[.15,.2,.26,.45]]]
    q = np.array([10,60,120])
    z,w = fit.infer(y,*a,q)
    x,u = fit.infer(y[::-1,::-1],*[f[::-1] for f in a],q[::-1])
    assert z.shape==(310,3) and np.isfinite(z).all() and (w>0).all() and len(w)==36
    np.testing.assert_allclose(w.sum(),1.)
    np.testing.assert_allclose(w,u,atol=1.e-13)
    np.testing.assert_allclose(z,x[::-1,::-1],atol=1.e-12)
    np.testing.assert_array_equal(z[:3],0.)
