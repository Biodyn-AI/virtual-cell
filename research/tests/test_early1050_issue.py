import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scripts import early1050_issue as pulse


def test_response_matches_three_states_and_translation_filter():
    for T,half in [(47.,4.),(120.,1200.),(88.,np.log(2.)*44.)]:
        b = np.log(2.)/half
        a = 2./T
        matrix = np.array([[-a,0,0,0],[a,-a,0,0],[0,a,-a,0],[0,0,b,-b]])
        clock = np.array([-1.,0.,.1,10.,T,500.,2880.])
        r,p = pulse.unit(clock[:,None],np.array([T]),np.array([half]))
        expected = np.stack([(expm(matrix*max(t,0.))[:,0]*np.exp(2)/2)[2:] for t in clock])
        np.testing.assert_allclose(np.c_[r,p],expected,atol=2.e-12)
        assert r[4,0]==1.


def test_empirical_matches_independent_quadrature():
    b = np.log(2.)/200.
    clock = np.array([0.,40.,200.,2880.])
    r,p = pulse.empirical(clock,np.array([78.]),np.array([2.]),np.array([200.]))
    for k,t in enumerate(clock):
        expected = quad(lambda s:b*np.exp(-b*(t-s))*
                        np.expm1(np.log(2.)*2*(s/78.)**2*np.exp(2-2*s/78.)),0,t)[0]
        np.testing.assert_allclose(p[k,0],expected,atol=1.e-10)
    assert r[0,0]==0.


def test_no_drive_no_response_and_midpoint_causality():
    t = np.array([0.,5.,10.,20.])
    args = np.array([20.,50.]),np.array([1.,2.]),np.array([200.,2000.])
    r,p = pulse.driven(t,np.zeros(4),*args)
    assert not r.any() and not p.any()
    r,p = pulse.driven(t,np.array([0.,0.,.6,.5]),*args)
    assert not r[:2].any() and not p[:2].any()
    for actual,expected in zip((r,p),pulse.unit(t[:,None]-7.5,args[0],args[2]),strict=True):
        np.testing.assert_allclose(actual,expected*np.array([.6,1.8]))
