"""1003. Separate conditional calculations agree on synthetic examples."""
import numpy as np
from test_systems_growth_calibration import earlier
from scripts import systems_growth_signal_verify as review
from scripts import systems_growth_signal as m
from scripts import systems_growth_signal_score as score


def test_rebuild_uses_contrasts():
    rng = np.random.default_rng(9984)
    e = 10.*rng.standard_normal((360,10))
    x = 70.+rng.normal(0.,2.,(60,10))
    cols = rng.normal(90.,15.,(420,6))
    counts = rng.integers(10,61,size=420)
    mass = rng.random(360)
    for mode in m.MODES:
        h = review.probabilities(cols,counts,mode)
        np.testing.assert_allclose(h,m.context(cols,counts,mode),atol=1.e-13)
        b,s = m.estimate(e,mass,h[:360],steps=0 if mode=='gaussian' else 8)
        m1,s1 = review.refit(e,mass,h[:360],mode=='gaussian')
        np.testing.assert_allclose(m1,b,atol=1.e-11)
        np.testing.assert_allclose(s1,s,atol=1.e-11)
        issued = m.predict(x,h[360:],b,s,mode)
        reconstructed = review.condition(x,h[360:],m1,s1,mode)
        np.testing.assert_allclose(issued,reconstructed,rtol=0.,atol=1.e-10)


def test_all_entries():
    labels = earlier()+m.prior.src.prior.src.NAMES+m.prior.src.NAMES+m.NAMES
    names,ix,groups = score.field(labels)
    checked,members,reselected = review.registry(labels)
    assert list(groups)==review.KEYS and names==checked
    assert members==[tuple(sorted(set(r))) for r in ix]
    for g,h in zip(groups.values(),reselected,strict=True):
        np.testing.assert_array_equal(g,h)
