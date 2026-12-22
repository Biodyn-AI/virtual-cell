import numpy as np
from scripts import citrate1072 as m
from scripts import citrate1072_verify as v


def test_independent_quantile_intersection_and_ties():
    x=np.array([[.2,.7,.1],[.4,.1,.5]])
    for weights in (np.array([.5,.5]),np.array([.2,.8])):
        np.testing.assert_allclose(v.middle(x,weights),m.median(x,weights),atol=1.e-12)
    rng=np.random.default_rng(42)
    for _ in range(24):
        x=rng.dirichlet(np.ones(6),6)
        weights=rng.dirichlet(np.ones(6))
        np.testing.assert_allclose(v.middle(x,weights),m.median(x,weights),atol=1.e-12)


def test_offset_projection_uses_only_nonnegative_shares():
    x=np.array([[1.1,-.2,.3,-.4,.2,.1],[.03,.01,.07,.07,.07,.2]])
    result=v.project(x)
    np.testing.assert_allclose(result,m.old.previous.base.project(x),atol=1.e-13)
    np.testing.assert_allclose(result.sum(1),1.,atol=1.e-13)
    assert np.min(result)>=0
