import numpy as np
import torch

from scripts import protein1044_replay as audit


def test_recover_transformed_profiles():
    rng = np.random.default_rng(16)
    torch.manual_seed(101)
    net = audit.m.issue.net.Network('joint').eval()
    x = rng.integers(0,40,(3,96,11))
    queries = [rng.integers(0,32,(i,5)) for i in (27,20,19)]
    templates = rng.lognormal(2,2,(9,11))
    maps = audit.scales(x,templates)
    np.testing.assert_allclose(maps,audit.m.factors(x,templates),rtol=1.e-12)
    for k in (0,1,11,12):
        expected = audit.m.predict([net],x,queries,maps[k])
        actual = audit.forecast([net],x,queries,maps[k])
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-6)


def test_combination_and_reverse_weights():
    rng = np.random.default_rng(15)
    p = rng.random((13,50,6))
    losses = rng.uniform(.06,.061,(4,10,5,6))
    w = audit.m.weights(losses)
    expected = audit.m.combine(p,w)
    weights,actual = audit.combine(losses,p)
    np.testing.assert_allclose(weights,w,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(expected,actual,rtol=0.,atol=1.e-12)
