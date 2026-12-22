import numpy as np
import pytest

from scripts import systems_cd4_hull as model


def test_recover_geometry_and_reject_bad_quarter_pair():
    rng = np.random.default_rng(905)
    x = rng.normal(size=(40,9))
    _,spec = model.prior.combinations(list('abcdefghi'))
    errors = np.array([np.mean((v*x[:,i]+(1-v)*x[:,j])**2) for i,j,v in spec])
    q,gap = model.geometry(9,spec,errors)
    np.testing.assert_allclose(q,x.T@x/40,rtol=0.,atol=1.e-14)
    assert gap<1.e-14
    errors[-1] += .02
    with pytest.raises(ValueError):
        model.geometry(9,spec,errors)


def test_single_domain_interior_and_boundary():
    for q,expected in [(np.diag([2.,1.]),2./3.),(np.array([[2.,1.],[1.,1.]]),1.)]:
        w,v = model.weights(q[None])
        lo,hi = model.bounds(q[None],w,v)
        assert lo-1.e-10<=expected<=hi+1.e-10
        assert hi-lo<1.e-7


def test_opposing_requirements_and_validation():
    q = np.stack([np.diag([5.,1.]),np.diag([1.,5.])])
    w,v = model.weights(q)
    lo,hi = model.bounds(q,w,v)
    assert lo-1.e-10<=1.5<=hi+1.e-10
    assert hi-lo<1.e-7
    np.testing.assert_allclose(w,.5,atol=1.e-7)
    for a,b in [(np.array([-1.,2.]),v),(w,np.ones(2))]:
        with pytest.raises(ValueError):
            model.bounds(q,a,b)
