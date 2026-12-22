import numpy as np
from scripts import protein1076_issue as m


def test_graph_reduces_to_1070_if_network_adds_nothing():
    rng = np.random.default_rng(4)
    a,b = rng.random((2,33,6))
    p = rng.random((7,33,6))
    q = rng.integers(0,8,(33,5))
    direct = np.tile(p[:3].mean(0),(5,1,1))
    designs = m.design(a,b,p,q,direct)
    previous = m.graph.design(a,b,p,q)
    np.testing.assert_allclose(designs[0][:,:,:18],previous[0])
    np.testing.assert_allclose(designs[-1][:,:,:18],previous[2])
    np.testing.assert_allclose(designs[0][:,:,18:],0.,atol=1.e-14)
    direct[1,0,0] += .1
    modified = m.design(a,b,p,q,direct)
    np.testing.assert_array_equal(designs[0],modified[0])
    assert np.abs(modified[1][:,:,18:]).max()>.09


def test_solve_extends_1070_and_no_graph_has_exact_zero_diffusion():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4,6,40,22))
    x[:,:,:,19:] = 0.
    stats = x.swapaxes(-1,-2)@x
    coef = m.solve(stats)
    np.testing.assert_allclose(coef[:,:18],m.graph.base.solve(stats[:,:,:19,:19],0),atol=1.e-12)
    np.testing.assert_array_equal(coef[:,18:],0.)
