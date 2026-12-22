import numpy as np
from scripts import division1066_certificate as c


def test_supporting_plane_bounds_every_exhibited_mixture():
    p = np.array([[.2,.7,.5],[.6,.8,.05],[.3,.8,.1],[.5,.4,.4]])
    y = np.array([1.,0.,1.,1.])
    w = np.array([.1,.4,.5])
    tangent = c.support(p,y,w)
    np.testing.assert_allclose(tangent@w,1-(p@w-y)**2)
    for z in np.vstack((np.eye(3),[.2,.2,.6])):
        assert np.all(tangent@z>=1-(p@z-y)**2-1.e-13)


def test_exact_ordered_compositions_in_verifier():
    weights,mass = c.group_draws(6)
    assert len(weights)==462 and mass.sum()==46656
    assert (mass>=147).sum()==121
    np.testing.assert_allclose(weights.sum(1),1)
