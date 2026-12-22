import numpy as np
from scripts.repeat_live_tail import attempts,conflict,screen,rank_limits


def test_two_draws_force_symmetric_estimate():
    g=np.array([np.diag([1.,4.]),np.diag([4.,1.])])
    trace=list(attempts(g,np.eye(2),np.ones(2),2,3))
    assert len(trace)==4
    for w,gain in trace:
        np.testing.assert_allclose(w,.5,atol=1.e-10)
        np.testing.assert_allclose(gain,-.25,atol=1.e-10)


def test_skew_conflict_needs_an_asymmetric_dual():
    # The two expected losses touch one at distinct mixture weights.
    a,b=np.diag([1.4,0.]),np.diag([0.,100.])
    alpha,w,limit=conflict(a,b,1.,1.)
    assert limit<0. and abs(w.sum()-1.)<1.e-10 and alpha==.75
    assert conflict(a,a,1.,1.) is None


def test_screen_only_when_both_gains_are_positive():
    gains=np.array([[.2,.3,-.4],[-.2,0.,.1]])
    assert screen(gains,0,1)
    assert not screen(gains,1,2)


def test_direct_quantiles_match_weighted_rule():
    values=np.arange(16384,dtype=float)[::-1]
    assert rank_limits(values,410)==(409,15974)
    assert rank_limits(values,205)==(204,16179)
    assert rank_limits(values,52)==(51,16332)
