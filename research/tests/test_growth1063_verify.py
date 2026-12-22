import numpy as np
import torch
from scripts import growth1063_verify as audit
from scripts import growth1063_issue as fit


def test_autograd_matches_numpy_finite_difference_with_missing_relations():
    rng = np.random.default_rng(1284)
    torch.manual_seed(2732)
    models = [fit.graph.Attention().double().eval() for _ in range(3)]
    weights = [{k:v.numpy() for k,v in m.state_dict().items()} for m in models]
    q = rng.normal(size=(8,16))
    t = rng.normal(size=(8,5,8,15))
    ok = rng.random(size=(8,5,8))>.5
    ok[1] = False
    actual = audit.recover(q,t,ok,weights)
    expected = fit.response(models,*map(torch.from_numpy,[q,t,ok]))
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-8)
    np.testing.assert_allclose(actual[:,:4],expected[:,:4],rtol=0.,atol=1.e-12)


def test_control_order_and_independent_signal_formula():
    rng = np.random.default_rng(1055)
    a,h,c = rng.normal(size=(3,17))
    features = rng.normal(size=(17,6))
    np.testing.assert_allclose(audit.reconstruct(a,h,c,features),fit.compose(a,h,c,features),atol=1.e-12)
