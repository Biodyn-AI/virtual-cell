import numpy as np
import pytest
from scripts import systems_protein_crossfit_direction as d


def test_reconstruct_and_bound():
    rng = np.random.default_rng(977)
    x,y,z = rng.normal(size=(3,20,73))
    def mse(t):
        return (((1-t)*x+t*y-z)**2).mean(1)
    terms = d.coefficients(*[mse(t) for t in (0.,.25,.5,.75,1.)])
    np.testing.assert_allclose(terms[:,0],mse(0.))
    np.testing.assert_allclose(terms[:,1],2*((x-z)*(y-x)).mean(1))
    np.testing.assert_allclose(terms[:,2],((y-x)**2).mean(1))
    t,free,bounded = d.optimum(terms)
    np.testing.assert_allclose(free,[mse(a)[i] for i,a in enumerate(t)])
    assert np.all(free<=bounded+1.e-13)
    for a in np.linspace(0,1,100):
        assert np.all(bounded<=mse(a)+1.e-13)
    with pytest.raises(AssertionError):
        d.coefficients(mse(0),mse(.75),mse(.5),mse(.25),mse(1))


def test_endpoint_sensitivity():
    terms = np.array([[2.,2.,1.],[5.,-4.,1.]])
    t,free,bounded = d.optimum(terms)
    np.testing.assert_allclose(t,[-1.,2.])
    np.testing.assert_allclose(free,[1.,1.])
    np.testing.assert_allclose(bounded,[2.,2.])
