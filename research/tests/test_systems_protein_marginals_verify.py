"""Confirm independent curve reconstruction and signed correction algebra."""
import numpy as np
import torch

from scripts import systems_protein_marginals as model
from scripts import systems_protein_marginals_verify as review


def test_reconstruct_network_weights():
    gen = np.random.default_rng(128)
    torch.manual_seed(1020)
    y = torch.tensor(gen.integers(0,4,(3,128,6)),dtype=torch.float32)
    x = torch.tensor(gen.normal(size=(3,177,25)),dtype=torch.float32)
    z = [v.numpy().astype(float) for v in x]
    for mode in model.net.MODES:
        net = model.net.Network(mode)
        w = {k:v.double().numpy() for k,v in net.state_dict().items()}
        a,q = review.forward(z,y.numpy(),w,mode)
        b,k = model.net.transform(net(x,y)[0].double(),mode!='no_balance')
        expected = np.vstack([model.net.twin.project(r) for r in b.detach().numpy()])
        np.testing.assert_allclose(a,expected,rtol=0.,atol=2e-6)
        np.testing.assert_allclose(q,np.vstack(k.detach().numpy()),rtol=0.,atol=2e-6)


def test_controlled_columns_and_assessment():
    assert model.NAMES==review.NAMES and model.REQUIRED==review.REQUIRED
    rng = np.random.default_rng(371)
    a,shift,previous = rng.random((3,19,6))
    direct = rng.random((4,19,6))
    knots = np.sort(rng.random((4,19,6,7)),axis=-1)
    weights = rng.normal(size=(6,35))
    features = model.features(a,shift,previous,direct,knots)
    raw = a+np.einsum('ij,ijkl->ikl',weights,features)
    expected = np.stack([model.source.project(p) for p in raw])
    actual = review.correct(weights,a,shift,previous,direct,knots)
    np.testing.assert_allclose(actual,expected,atol=1.e-13)


def test_identical_curve_in_every_cell_becomes_uniform():
    knots = np.broadcast_to(np.linspace(.1,.45,7),(9,6,7))
    means,shape = review.integrate(knots)
    np.testing.assert_allclose(means,.5,atol=1.e-12)
    np.testing.assert_allclose(shape,np.broadcast_to(np.arange(1,8)/8,knots.shape),atol=1.e-12)
