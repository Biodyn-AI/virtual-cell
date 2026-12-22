import numpy as np
from scripts.protein1100 import features, solve, simplex
from scripts import protein1076_issue as prev


def test_legacy_recovery():
    stats = []
    rng = np.random.default_rng(42)
    for _ in range(4):
        stats.append(prev.graph.base.moments(rng.normal(size=(90,6,21)), rng.normal(size=(90,6))))
    stats = np.asarray(stats)
    np.testing.assert_allclose(solve(stats,[.002]*3+[.01]*15+[.002,.01,.01]),prev.solve(stats), atol=1e-13)


def test_control_excludes_new_assays():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=(80,6))
    x = rng.normal(size=(80,6,21))
    y = rng.normal(size=(80,6,21))
    y[:,:,:18] = x[:,:,:18]
    first = features(a,x,y)
    y[:,:,18:] += rng.normal(size=(80,6,3))
    second = features(a,x,y)
    for name in ('old_only','shrink_only'):
        np.testing.assert_allclose(first[name][0],second[name][0])
    assert not np.allclose(first['context'][0],second['context'][0])
    for u,lam in first.values():
        np.testing.assert_allclose(u.mean(0),0,atol=1e-13)
        assert len(lam)==u.shape[2]


def test_simplex_on_boundary_and_interior():
    for target,expected in [([.2,.3],[.2,.3]),([.8,.6],[.6,.4]),([-.4,2.],[0.,1.])]:
        z = np.column_stack((target,np.eye(2)))
        np.testing.assert_allclose(simplex(z.T@z),expected,atol=1e-10)
    np.testing.assert_allclose(simplex(np.zeros((3,3))),[0.,0.])
