import numpy as np
from scripts import systems_citrate_reference as model


def test_literal_intervals_redraw_and_reverse():
    p = np.array([.3,0.,.7])
    t = np.array([.1,.4,.5])
    got = model.transition(p,t)
    np.testing.assert_allclose(got[0],[1/3,2/3,0.],atol=1.e-14)
    np.testing.assert_allclose(got[1],t)
    np.testing.assert_allclose(got[2],[0.,2/7,5/7],atol=1.e-14)
    np.testing.assert_allclose(model.transition(p,t,True)[0],[0.,0.,1.],atol=1.e-14)
    np.testing.assert_allclose(p@got,t)
    np.testing.assert_allclose(model.transition(p,t,True).sum(1),1.)


def test_empty_prior_diagonal_uses_only_feasible_counts():
    q = np.zeros((5,3))
    q[0,0] = 1.
    observed = np.eye(7)[3]
    table = model.condition(q,observed)
    assert np.count_nonzero(table)==3
    np.testing.assert_allclose(table[table>0],1/3)
    np.testing.assert_allclose(model.spectrum(table),observed)


def test_ordered_transport_matches_four_loop_definition_and_preserves_total():
    rng = np.random.default_rng(625)
    def joint():
        return np.outer(rng.dirichlet(np.ones(5)),rng.dirichlet(np.ones(3)))
    ref,tumor = joint(),joint()
    observed = rng.dirichlet(np.ones(7))
    transition = model.transfers(ref,tumor,observed)
    a = model.transition(ref.sum(1),tumor.sum(1))
    b = model.transition(ref.sum(0),tumor.sum(0))
    table = model.condition(ref,observed)
    direct = np.zeros(7)
    for i,j,k,h in np.ndindex(5,3,5,3):
        direct[k+h] += table[i,j]*a[i,k]*b[j,h]
    np.testing.assert_allclose(transition['full'],direct,rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(transition['both'],model.spectrum(tumor),atol=1.e-13)
    same = model.transfers(ref,ref,observed)
    for k in ['full','total']:
        np.testing.assert_allclose(same[k],observed,atol=1.e-13)
    for v in transition.values():
        assert abs(v.sum()-1.)<1.e-12 and v.min()>=0.
