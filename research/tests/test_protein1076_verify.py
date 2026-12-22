import numpy as np
from scripts import protein1076_verify as audit
from scripts import protein1076_issue as m


def test_independent_graph_and_joint_regression():
    rng = np.random.default_rng(128)
    query = rng.integers(0,8,(39,5))
    a,b = rng.random((2,39,6))
    p = rng.random((7,39,6))
    direct = rng.random((5,39,6))
    x = m.design(a,b,p,query,direct)
    np.testing.assert_allclose(x,audit.graph(a,b,p,query,direct),atol=2.e-13)
    draws = rng.random((4,6,36,22))
    stats = draws.swapaxes(2,3)@draws
    np.testing.assert_allclose(m.solve(stats),audit.regress(stats),atol=2.e-13)


def test_pooled_gain_preserves_site_and_pair_omissions():
    u = np.full(16534,.5)
    v = np.full(46656,.5)
    r = audit.gain(u,v,u*2,v*2)
    assert r['percent']==50. and r['cohort_interval']==[50.,50.]
    assert len(r['person_omissions'])==140 and len(r['site_omissions'])==6 and len(r['pair_omissions'])==3
