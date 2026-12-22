"""Validate pair likelihoods, identical starts and receiving-cohort isolation."""
import numpy as np
import pytest
import torch

from scripts.repeat_percentile_pair import PairModel, observed_probability, adapt, fit
from scripts.repeat_sparse_distill import new_model, sparse


def test_product_initialization_matches_inherited_count_distributions():
    torch.manual_seed(21)
    parent = new_model().eval()
    ref = torch.randint(0, 100, (2, 16, 13)).float()
    query = torch.randint(0, 100, (2, 8, 7)).float()
    q, pair, components = PairModel(parent)(ref, query)
    torch.testing.assert_close(q, sparse(parent, ref, query), rtol=0., atol=3e-7)
    torch.testing.assert_close(pair, pair.sum(-1, keepdim=True)*pair.sum(-2, keepdim=True))
    assert components.shape == (2, 8, 2, 4, 64)
    assert not parent.output[1]._forward_hooks


def test_joint_probability_preserves_both_margins_and_handles_tail_bins():
    weights = torch.eye(4)[None, None]/4.
    cdf = torch.zeros(1, 1, 2, 4, 64)
    cdf[:, :, :, :2] = 1.
    same = torch.tensor([[[0., 0.]]])
    opposite = torch.tensor([[[0., 4000.]]])
    assert observed_probability(weights, cdf, same, joint=True).item() == .5
    assert observed_probability(weights, cdf, opposite, joint=True).item() == 0.
    for target in [same, opposite]:
        assert observed_probability(weights, cdf, target, joint=False).item() == .25


def test_matched_updates_diverge_without_mutating_the_parent():
    torch.manual_seed(13)
    parent = new_model().eval()
    initial = {k: v.clone() for k, v in parent.state_dict().items()}
    rng = np.random.default_rng(42)
    x, y = rng.integers(30, size=(2, 3, 128, 6))
    states = adapt(parent, x, y, 44, steps=3, batch=2)
    assert set(states) == {'joint', 'marginal'}
    assert not torch.equal(states['joint']['pair.weight'], states['marginal']['pair.weight'])
    assert all(torch.equal(v, initial[k]) for k, v in parent.state_dict().items())
    with pytest.raises(ValueError):
        adapt(parent, x[:, :-1], y, 44, steps=1)


def test_seventy_first_input_is_isolated_and_uses_only_its_matched_arm():
    from scripts.repeat_percentile_dpt import NAMES
    rng = np.random.default_rng(44)
    gram = {s: np.diag(rng.random(72)) for s in 'ABCDEF'}
    labels = NAMES+['direct_marginal', 'direct_pair']
    base = fit(gram, 'B', labels)
    gram['B'][:] = np.nan
    altered = fit(gram, 'B', labels)
    for k, weights in base.items():
        np.testing.assert_array_equal(weights, altered[k])
        assert weights.sum() == pytest.approx(1.)
    assert base['marginal_extension'][-1] == base['pair_extension'][-2] == 0.
    with pytest.raises(ValueError):
        fit(gram, 'B', labels[::-1])
