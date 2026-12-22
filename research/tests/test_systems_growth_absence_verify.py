"""1008. Compare the independent implementation on artificial estimates."""
import numpy as np
from test_systems_growth_calibration import earlier
from scripts import systems_growth_absence_verify as review
from scripts import systems_growth_absence as m
from scripts import systems_growth_absence_score as score


def test_rebuild_ridge_design_and_switches():
    rng = np.random.default_rng(9984)
    x = rng.normal(100.,18.,size=(300,6))
    rates = rng.uniform(.1,.98,size=(300,3,4))
    rates[:,:,2] *= 500.
    p = rng.normal(80.,16.,size=(300,10))
    n = rng.integers(30,60,size=len(x))
    a,b = p[:,4:7].mean(1),p[:,[2,8]].mean(1)
    w = rng.uniform(0.,1.,size=len(x))
    w /= w.sum()
    y = rng.normal(50.,12.,size=len(x))
    default = p[:,1]
    ok = n>=54
    for mode in m.MODES:
        key = mode if mode in m.MODES[:5] else 'full'
        z = m.design(x,n,rates,a,b,key)
        coef = m.learn(z,w,y,a,b)
        design = review.features(x,n,rates,a,b,key)
        np.testing.assert_allclose(z,design,atol=1.e-12)
        beta = review.refit(design,y,w,a,b)
        np.testing.assert_allclose(beta,coef,atol=1.e-10)
        issued = m.apply(default,a,b,ok,z@coef,mode)
        reconstructed = review.switch(default,a,b,ok,design@beta,mode)
        np.testing.assert_allclose(issued,reconstructed,rtol=0.,atol=1.e-10)


def test_all_entries():
    labels = earlier()+m.prior.src.prior.src.prior.src.NAMES+m.prior.src.prior.src.NAMES+m.prior.src.NAMES+m.NAMES
    names,ix,groups = score.field(labels)
    checked,members,reselected = review.registry(labels)
    assert list(groups)==review.KEYS and names==checked
    assert members==[tuple(sorted(set(r))) for r in ix]
    for g,h in zip(groups.values(),reselected,strict=True):
        np.testing.assert_array_equal(g,h)
