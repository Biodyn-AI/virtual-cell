"""1016. Compare the independent conditioning calculation and conventional features."""
import numpy as np
import pandas as pd
from scripts import systems_growth_repeats_verify as check
from scripts import systems_growth_repeats as m


def test_separate_conditional_mixture():
    rng = np.random.default_rng(16)
    group = np.repeat(np.arange(20),rng.integers(2,7,20))
    z = rng.normal(size=(len(group),3))
    state = m.statistics(z,group)
    for k in (1,5):
        theta = m.fit(*state,k,False)
        reference = m.predict(*state,theta)
        np.testing.assert_allclose(check.conditional(*state,theta),reference,atol=2.e-10)
    q = [a[:3]*0 for a in state]
    np.testing.assert_allclose(check.conditional(*q,theta),m.predict(*q,theta),atol=2.e-10)


def test_refit_history_design():
    g = np.repeat(np.arange(4),[2,3,4,5])
    hide = np.r_[g[1:]!=g[:-1],True].astype(int)
    t = pd.DataFrame(dict(g=g,hide=hide,day=np.arange(len(g)),date=np.arange(len(g)).astype(str)))
    i,j = m.d.matches(t,True)
    raw = np.random.default_rng(23).normal(100.,15.,size=(len(g),3))
    x,small,a = m.design(t,raw,i,j)
    calculated,plain,_ = check.inputs(t,raw,i)
    np.testing.assert_allclose(x,calculated)
    np.testing.assert_allclose(small,plain)
