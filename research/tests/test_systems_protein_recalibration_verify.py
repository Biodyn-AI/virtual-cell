"""Cross-check masked network responses, reliability fits and paired forecasts."""
import numpy as np
import torch

from scripts import systems_protein_recalibration as model
from scripts import systems_protein_recalibration_verify as review


def test_recover_masked_network():
    gen = np.random.default_rng(128)
    torch.manual_seed(1025)
    y = torch.tensor(gen.integers(0,4,(3,128,6)),dtype=torch.float32)
    x = torch.tensor(gen.normal(size=(3,128,25)),dtype=torch.float32)
    net = model.net.net.Network('balanced')
    w = {k:v.double().numpy() for k,v in net.state_dict().items()}
    a,q = review.predict([v.numpy().astype(float) for v in x],y.numpy(),[w])
    b,k = model.net.mask(x,y,[net])
    np.testing.assert_allclose(a,b,rtol=0.,atol=2e-6)
    np.testing.assert_allclose(q,k,rtol=0.,atol=2e-6)


def test_reference_and_transferred_features():
    rng = np.random.default_rng(981)
    y = rng.integers(0,3,size=(3,128,6))
    def example(shape):
        return rng.random(shape),rng.random(shape),np.sort(rng.random((*shape,7)),axis=-1)
    ref = example(y.shape)
    query = example((61,6))
    ends = np.array([18,30,61])
    expected = model.net.corrections(y,ref,query,ends)
    actual = review.features(y,ref,query,ends)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-13)


def test_person_components():
    assert model.NAMES==review.NAMES and model.REQUIRED==review.REQUIRED
    rng = np.random.default_rng(371)
    a,shift,direct = rng.random((3,19,6))
    extra = rng.random((5,4,19,6))
    weights = rng.normal(size=(10,42))
    features = model.features(a,shift,direct,extra)
    raw = a+np.einsum('ij,ijkl->ikl',weights,features)
    expected = np.stack([model.source.project(p) for p in raw])
    actual = review.correct(weights,a,shift,direct,extra)
    np.testing.assert_allclose(actual,expected,atol=1.e-13)
