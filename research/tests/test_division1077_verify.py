import numpy as np
from scripts import division1077_verify as audit
from scripts import division1077 as m


def test_independent_numpy_formula_matches_shared_head():
    m.torch.manual_seed(187)
    net = m.State()
    params = {'k'+k:v.detach().numpy() for k,v in net.state_dict().items()}
    rng = np.random.default_rng(358)
    x,p = rng.normal(size=(6,14)),rng.normal(size=6)
    expected = net.delta(m.tensor(x),m.tensor(p)).detach().numpy()
    np.testing.assert_allclose(audit.infer(params,'k',x,p),expected,atol=2.e-7)


def test_weighted_draws_have_exact_multiplicity():
    for n in (3,6,7):
        a,b = audit.schedule(n)
        x,y = audit.score.score.draws(n)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,y)
        assert b.sum()==n**n


def test_ranks_independent_and_tie_aware():
    z = np.array([[0,2],[0,2],[0,4],[-1,3],[2,1]],dtype=float)
    np.testing.assert_allclose(audit.normal(z,3),m.rank(z,3),atol=1.e-7,rtol=0.)
