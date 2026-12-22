"""998. Validate perfect-choice bounds on finite data before using any scores."""
import numpy as np
from scripts import systems_growth_copula_envelope as oracle


def test_known_breakpoint_with_ties_and_no_supported_direction():
    error = np.array([4.,2.,8.,3.,5.])
    movement = np.array([4.,2.,1.,0.,0.])
    w = np.full(5,.2)
    assert np.isclose(oracle.crossing(error,movement,w,2.4),4.)
    assert np.isclose(oracle.crossing(error,movement,w,1.6),8.)
    assert oracle.crossing(error,movement,w,1.4) is None
    assert oracle.crossing(error,movement,w,6.)==0.


def test_hull_matches_all_choices_including_zero():
    y = np.array([5.,-4.,1.,-5.,3.])
    base = np.array([1.,0.,4.,0.,3.])
    candidates = np.array([[3.,5.],[-5.,-1.],[2.,10.],[1.,2.],[10.,4.]])
    mass = np.array([.1,.2,.3,.25,.15])
    report = oracle.bound(y,base,candidates,mass,1.7)
    np.testing.assert_allclose(report['unit_error'],1.55)
    np.testing.assert_allclose(report['reachable_weight'],.6)
    np.testing.assert_allclose(report['floor'],1.25)
    # At .8 the second well reaches its target. The remaining slope is
    # .1*4 + .3*2, so the gap .05 at .8 requires .05 more.
    np.testing.assert_allclose(report['tie_multiplier'],.85)
