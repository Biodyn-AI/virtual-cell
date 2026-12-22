import numpy as np
from scripts import division1054 as d


def test_common_map_ties_and_conflicting_panels():
    # Identical scores with opposite targets force a constant common optimum.
    p = np.array([.2,.8,.2,.8])
    y = np.array([0.,1.,1.,0.])
    records = np.array([0,0,1,1])
    for family in ('affine','monotone'):
        solve = d.solver(p,y,records,family)
        bounds = d.bound(solve,np.eye(2)/.5)
        np.testing.assert_allclose([bounds['attained'],bounds['upper']],[50.,50.],atol=1.e-6)
        np.testing.assert_allclose(bounds['loss'],[.25,.25],atol=1.e-7)


def test_required_omission_changes_the_bound():
    p = np.array([.7,.7,.7])
    y = np.array([0.,0.,1.])
    solve = d.solver(p,y,np.arange(3),'monotone')
    point = np.array([[.5,.5,0.],[0.,0.,1.]])/.5
    pressure = np.vstack((point,[10.,0.,0.]))
    assert d.bound(solve,point)['attained']>49.99
    tighter = d.bound(solve,pressure)
    assert tighter['upper']<15 and tighter['upper']>=tighter['attained']-1.e-10


def test_uniform_improvement_must_cover_the_worst_gate():
    reference = dict(gain=-.02,omission=[-.12,.04],absolute={'99375':[-.1,.1]})
    assert d.uniform(reference)==.12
    reference['omission'][0]=-.04
    assert d.uniform(reference)==.1
    reference['gain']=-.15
    assert d.uniform(reference)==.15


def test_class_threshold_recovers_weighted_bootstrap_crossing():
    gap = np.array([-.02,-.04,.01])
    mass = np.array([30,1,70])
    penalty = np.array([.05,.10,.01])
    assert abs(d.threshold(gap,penalty,mass)-.4)<1.e-9
    assert d.threshold(gap,np.zeros(3),mass) is None
