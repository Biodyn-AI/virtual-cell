import numpy as np
from scripts import systems_cd4_affine as m


def test_recentered_support_touches_at_anchor_and_bounds_every_mixture():
    rng = np.random.default_rng(936)
    residual = rng.normal(size=(8,10,5))
    gram = residual.transpose(0,2,1)@residual/10
    z = rng.uniform(size=8)
    anchor = rng.dirichlet(np.ones(5),2)
    draws = rng.multinomial(8,[1/8]*8,64)/8
    rival = rng.uniform(size=64)
    def losses(pair):
        weights = (1-z[:,None])*pair[0]+z[:,None]*pair[1]
        return draws@np.square((residual@weights[:,:,None])[:,:,0]).mean(1)-rival
    lines,excess = m.support(gram,draws,rival,z,anchor)
    np.testing.assert_allclose(excess,losses(anchor),atol=2.e-15)
    for k in range(2):
        np.testing.assert_allclose(lines[:,k]@anchor[k],(excess-1.e-8)/2,atol=1.e-14)
    for _ in range(20):
        pair = rng.dirichlet(np.ones(5),2)
        assert np.all((lines*pair).sum((1,2))<=losses(pair))


def test_two_simplex_constraints_and_weighted_normal_equations():
    rows = np.array([[[0.,1.],[2.,0.]],[[1.,0.],[0.,2.]]])
    point,dual = m.separate(rows)
    np.testing.assert_allclose(point.sum(1),1.)
    np.testing.assert_allclose(dual,[.5,.5])
    np.testing.assert_allclose((rows*point).sum((1,2)),1.5)
    z = np.array([0.,1.])
    gram = np.array([np.diag([1.,2.]),np.diag([4.,1.])])
    np.testing.assert_allclose(m.initial(gram,z),[[2/3,1/3],[.2,.8]],atol=1.e-6)


def test_incompatible_draws_and_successful_counterexample():
    z = np.zeros(2)
    draws = np.repeat(np.eye(2),128,axis=0)
    gram = np.array([np.diag([1.,100.]),np.diag([100.,1.])])
    no,_ = m.search(gram,draws,np.ones(256),z,4)
    assert no['excluded'] and no['slack']>1.e-7
    yes,_ = m.search(gram,draws,np.ones(256),np.array([0.,1.]),4)
    assert not yes['excluded']
