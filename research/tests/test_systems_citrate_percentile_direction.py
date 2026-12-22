"""985 supplementary analysis. Continuous breakpoints and paired reselection."""
import numpy as np
from scripts import systems_citrate_percentile_direction as m


def test_common_vs_tumor_optima_and_ties():
    d = np.array([3,5])
    start = np.array([[-.3,.3],[.1,-.1]])
    end = np.array([[.1,-.1],[.3,-.3]])
    W = np.array([[.5,.5],[1.,0.],[0.,1.]])
    joint,per_tumor,slopes,local = m.envelope(d,start,end,W)
    np.testing.assert_allclose(joint,[.125,0.,.1],atol=1.e-14)
    np.testing.assert_allclose(per_tumor,[.05,0.,.1],atol=1.e-14)
    np.testing.assert_allclose(slopes,[.75,.75,0.])
    np.testing.assert_allclose(local,[.75,0.])
    assert m.recheck(d,start,end,W,joint,per_tumor)<1.e-12
    a,b,c,e = m.envelope(d,start,start,W)
    np.testing.assert_allclose(a,[.2,.3,.1])
    np.testing.assert_equal(a,b)
    np.testing.assert_equal(c,0.)
    np.testing.assert_equal(e,0.)
    assert m.recheck(d,start,start,W,a,b)<1.e-12


def test_person_not_specimen_weight_and_median_certificate():
    rng = np.random.default_rng(59)
    d = np.array([2,4,4,4,4,3,3,4])
    a,b = rng.normal(size=(2,len(d),6))
    W = rng.dirichlet(np.ones(3),121)
    joint,free,_,_ = m.envelope(d,a,b,W)
    assert np.all(free<=joint+1.e-12)
    assert m.recheck(d,a,b,W,joint,free)<1.e-12
    assert m.recheck(d,a,b,W,joint+.01,free)>.009
    assert m.recheck(d,a,b,W,joint,free+.02)>.019
