"""Small independent reconstruction with reference ties and unbalanced cell populations."""
import numpy as np

from scripts import systems_protein_orderflow as model
from scripts import systems_protein_orderflow_verify as verifier


def test_rebuild_order_and_population_terms():
    rng = np.random.default_rng(550)
    x = [rng.integers(0,u,(128+size,5)) for u,size in ((2,30),(5,47),(8,55),(2,51))]
    x[1][:,1] = 0
    y = rng.integers(0,7,(4,128,6))
    y[0,:,3] = 0
    p = rng.random((183,6))
    np.testing.assert_allclose(verifier.recover(x,y,p),model.features(x,y,p),rtol=0.,atol=2e-13)


def test_selections():
    assert model.NAMES == verifier.NAMES
    assert list(verifier.selections()) == [(a,b.tolist(),c) for a,b,c in model.selections()]
