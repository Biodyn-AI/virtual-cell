import numpy as np
from scripts import division1066 as d


def test_compatible_mixture_requires_both_laboratories():
    # The only useful forecast is a different one in each recording.
    z = np.asarray([[1.,0.],[0.,1.]])
    risk = z[:,:,None]*z[:,None,:]/.5
    fit = d.optimize(risk)
    np.testing.assert_allclose(fit['weights'],[.5,.5],atol=1.e-7)
    np.testing.assert_allclose([fit['lower'],fit['upper']],[50.,50.],atol=1.e-6)


def test_tangent_certificate_for_incompatible_lab_requirements():
    z = np.asarray([[1.,0.,.7],[0.,1.,.7],[.3,.3,.2]])
    risk = z[:,:,None]*z[:,None,:]/.2
    fit = d.optimize(risk)
    assert fit['upper']<0
    np.testing.assert_allclose([fit['lower'],fit['upper']],[-25.,-25.],atol=1.e-5)


def test_oracle_and_interior_cannot_beat_each_endpoint():
    p = np.array([[.2,.9,.4],[.65,.3,.9],[.1,.1,.1]])
    y = np.array([1.,0.,1.])
    oracle = d.selector(p,y)
    np.testing.assert_allclose(oracle,[.9,.3,.1])
    for mix in ([1,0,0],[.5,.1,.4],[.25,.25,.5]):
        assert np.all((oracle-y)**2<=(p@mix-y)**2+1.e-12)


def test_frequency_must_cover_both_quantile_endpoints():
    parent = np.array([146,147,46363])
    np.testing.assert_equal(d.compulsory(parent),[1,2])
    _,mass = d.draws(6)
    assert len(d.compulsory(mass))==121
