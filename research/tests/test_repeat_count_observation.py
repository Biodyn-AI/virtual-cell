"""Count distributions are mixed over rates before scoring against observed counts."""
import numpy as np
import pytest
import torch

from scripts.repeat_antigen import MarkerEstimator
from scripts.repeat_count_observation import Observation, kernel
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID


def test_poisson_zero_and_probability_recursion():
    rates = np.array([0.,.1,1.,2.,10.])
    cdf = kernel(rates)
    np.testing.assert_array_equal(cdf[0],np.ones(len(GRID)-1))
    term = np.exp(-rates)
    total = term.copy()
    for k in range(16):
        if k:
            term *= rates/k
            total += term
        np.testing.assert_allclose(cdf[:,k],total,atol=2.e-15)
    assert np.all(np.diff(cdf,axis=1)>=-1.e-14)
    assert np.all(np.diff(cdf,axis=0)<=1.e-14)
    with pytest.raises(ValueError):
        kernel(np.array([1.,-.1]))


def test_mixing_matches_direct_probabilities():
    layer = Observation(MarkerEstimator(CaptureEstimator('mixture')))
    n = len(layer.rates)
    cumulative = torch.zeros(2,n-1)
    cumulative[0,:] = 1.
    cumulative[1,10:] = .25
    cumulative[1,36:] = 1.
    actual = layer.observe(cumulative)
    assert actual.shape==(2,len(GRID)-1)
    torch.testing.assert_close(actual[0],torch.ones_like(actual[0]))
    expected = np.array([.25,.75])@kernel(layer.rates[[10,36]].numpy())
    np.testing.assert_allclose(actual[1].numpy(),expected,atol=2.e-7)


def test_matching_weights_are_unmodified_and_training_is_differentiable():
    torch.manual_seed(19)
    reference = torch.randint(0,40,(2,128,27)).float()
    query = torch.randint(0,40,(2,16,20)).float()
    first = MarkerEstimator(CaptureEstimator('mixture'))
    initial = first.state_dict()
    model = Observation(first)
    assert len(model.model.base.threshold)==len(model.rates)-1
    assert len(model.rates)>len(GRID)
    assert all(torch.equal(value,initial[k]) for k,value in model.model.state_dict().items())
    torch.testing.assert_close(model.model.base.threshold.exp()-1,
                               (model.rates[1:]+model.rates[:-1])/2,atol=1.e-5,rtol=1.e-5)
    y = model(reference,query)
    assert y.shape==(2,16,7,len(GRID)-1)
    assert y.min()>=0 and y.max()<=1 and y.diff().min()>=-1.e-6
    y.mean().backward()
    assert model.model.adjust.weight.grad.norm()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with torch.no_grad():
        reduced = model(reference,query[:,:3])
    torch.testing.assert_close(y[:,:3],reduced,atol=3.e-6,rtol=2.e-6)
