"""Arithmetic of the post hoc decomposition uses a common denominator."""
import numpy as np
from scripts import systems_citrate_latent_stages as m


def test_repeated_tumors_and_credit_have_correct_denominators():
    ids = np.array([4,4,5,6])
    values = np.array([[.7,.4,.5],[.5,.4,.3],[.4,.3,.2],[.5,.5,.5]])
    stages = m.decompose(ids,values)
    np.testing.assert_allclose(stages['losses'],[.5,.4,1.1/3])
    first,second,all_steps = [stages[k] for k in m.STAGES]
    np.testing.assert_allclose([r['percent'] for r in (first,second,all_steps)], [20.,20/3,80/3])
    assert first['people']==dict(positive=2,tied=1,negative=0)
    assert len(second['omissions'])==3
    for a,b,c in zip(first['omissions'],second['omissions'],all_steps['omissions'],strict=True):
        np.testing.assert_allclose(a['percent']+b['percent'],c['percent'])


def test_eight_donor_intervals_keep_exact_support():
    rng = np.random.default_rng(907)
    values = rng.uniform(.1,.5,(8,3))
    stages = m.decompose(np.arange(8),values)
    for k in m.STAGES:
        assert [r['draws'] for r in stages[k]['intervals']]==[16384,65536,6435]
        for r in stages[k]['intervals']:
            assert r['absolute']['lower975']<r['absolute']['upper975']
