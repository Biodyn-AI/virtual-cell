import numpy as np
from scripts import systems_division_analogues as m


def test_sufficient_statistics_reproduce_cellwise_weighted_fit():
    rng = np.random.default_rng(42)
    f = np.array([3,5,3,3,5,6,6])
    h = np.array([2,4,2,4,2,2,2])
    ix = m.images(f,h)
    x = rng.normal(size=(len(f),5))
    y = rng.normal(size=len(f))
    weights = rng.uniform(.01,2.,(4,len(ix)))
    solved = m.solve(weights,m.moments(x,y,ix))
    for row,beta in zip(weights,solved):
        w = np.empty(len(f))
        for j,take in enumerate(ix):
            w[take] = row[j]
        w *= len(w)/w.sum()
        expected = np.linalg.solve((x.T*w)@x+np.eye(x.shape[1]),x.T@(w*y))
        np.testing.assert_allclose(beta,expected,atol=2.e-13)


def test_matching_uses_training_scale_and_only_the_current_image():
    training = np.array([[0,1.],[2.,1.]])
    test = np.array([[0,1.],[1,1.]])
    dist = m.distances(training,test)
    np.testing.assert_allclose(dist,[[0,2],[.5,.5]])
    test[1] = 100
    np.testing.assert_allclose(m.distances(training,test)[0],dist[0])


def test_uniform_weights_recover_996_and_later_queries_cannot_change_earlier_ones():
    rng = np.random.default_rng(18)
    f = np.tile([5,5,7,9,9,9,9],6)
    h = np.repeat([24,32,36,46,48,50],7)
    n = 28
    z = rng.normal(scale=.03,size=(len(h),5))
    y = rng.normal(scale=.2,size=n)
    a = rng.uniform(.01,.3,len(h)-n)
    x = rng.uniform(size=(len(h),30))
    phase = rng.uniform(.01,.3,len(h))
    p,stats = m.fit(z,y,f,h,a,x,phase)
    ref,_ = m.parent.fit(z,y,f,h,a)
    np.testing.assert_allclose(p['uniform'],ref[:,1],atol=1.e-12)
    assert np.all((stats['early']>=0)&(stats['early']<=1.))
    x[-7:] *= 100
    z[-7:] *= -100
    q,_ = m.fit(z,y,f,h,a,x,phase)
    for name in p:
        np.testing.assert_allclose(p[name][:7],q[name][:7],atol=1.e-12)
        assert np.isfinite(p[name]).all() and (p[name]>=0).all() and (p[name]<=1.).all()


def test_singleton_frames_can_contribute_to_level_only():
    f = np.arange(10)
    hours = np.repeat([24,36,48], [3,3,4])
    p,_ = m.fit(np.ones((10,5)),np.ones(6),f,hours,np.full(4,.3),np.ones((10,30)),np.full(10,.1))
    np.testing.assert_allclose(p['cell'],.3)
    np.testing.assert_allclose(p['level'],p['joint'])
