"""Independent spectral network and projection checks."""
import numpy as np
import torch

from scripts import systems_protein_spectrum as model
from scripts import systems_protein_spectrum_verify as review


def test_reconstruct_network_weights():
    gen = np.random.default_rng(128)
    torch.manual_seed(1013)
    y = torch.tensor(gen.integers(0,4,(3,128,6)),dtype=torch.float32)
    x = torch.tensor(gen.normal(size=(3,177,25)),dtype=torch.float32)
    z = [v.numpy().astype(float) for v in x]
    for mode in model.net.DIRECT:
        fit_mode = 'joint' if mode=='cycle' else mode
        net = model.net.Network(fit_mode)
        w = {k:v.double().numpy() for k,v in net.state_dict().items()}
        a = review.forward(z,y.numpy(),w,mode)
        b = net(x,y,cycle=mode=='cycle')[0].detach().numpy()
        expected = np.vstack([model.net.twin.project(r) for r in b])
        np.testing.assert_allclose(a,expected,rtol=0.,atol=2e-6)


def test_controlled_columns_and_assessment():
    assert model.NAMES==review.NAMES
    for (a,x),(b,y) in zip(model.selections(),review.selections(),strict=True):
        assert a==b
        np.testing.assert_array_equal(x,y)
    assert model.REQUIRED==review.REQUIRED
