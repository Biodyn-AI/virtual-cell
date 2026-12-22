import numpy as np
import pytest
import torch

from scripts.repeat_percentile_state_adaptation import adapt, example, marginal_loss
from scripts.repeat_percentile_state_training import StateModel
from scripts.repeat_sparse_distill import new_model
from scripts.repeat_surface_network import GRID


def test_cutoffs_and_labels_are_computed_from_disjoint_subsets():
    torch.manual_seed(23)
    x = torch.arange(128.).repeat(4, 6, 1).transpose(1, 2)
    y = torch.stack([x[..., 0], 127-x[..., 0], *[x[..., 0]]*4], 2)
    ref, query, index, labels = example(x, y)
    assert ref.shape == (8, 96, 13) and query.shape == (8, 32, 7)
    for r, q, i, t in zip(ref, query, index, labels, strict=True):
        assert len(set(r[:, 0].tolist()) | set(q[:, 0].tolist())) == 128
        cut = np.sort(r[:, 7:9].numpy(), 0)[47]
        snapped = GRID[:-1][np.abs(GRID[:-1, None]-cut).argmin(0)]
        np.testing.assert_array_equal(GRID[i.numpy()], snapped)
        expected = (q[:, 0].numpy()>snapped[0]).astype(int)+2*(127-q[:, 0].numpy()>snapped[1])
        np.testing.assert_array_equal(t.numpy(), expected)


def test_same_margins_same_loss_even_when_joint_answers_differ():
    probs = torch.tensor([[[.4, .1, .1, .4], [.2, .3, .3, .2]]], dtype=torch.float64)
    labels = torch.tensor([[0, 3]])
    loss = marginal_loss(probs.log(), labels)
    assert loss.item() == pytest.approx(2*np.log(2))


def test_marginal_gradients_and_unequal_probabilities():
    logits = torch.randn(4, 7, 4, dtype=torch.float64, requires_grad=True)
    labels = torch.arange(28).reshape(4, 7)%4
    p = logits.softmax(-1)
    expected = 0.
    for j in (0, 1):
        m = p[..., j+1]+p[..., 3]
        expected -= torch.where(((labels >> j)%2).bool(), m, 1.-m).log().mean()
    loss = marginal_loss(logits, labels)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad.isfinite().all() and logits.grad.abs().max() > 0


def test_tiny_adaptation_preserves_the_original_network_and_uses_both_arms():
    x = np.random.default_rng(42).integers(1, 50, (4, 128, 6))
    net = StateModel(new_model())
    before = net.base.project.weight.detach().clone()
    fits = adapt(net, x, x, 523031, steps=2)
    torch.testing.assert_close(net.base.project.weight, before)
    assert set(fits) == {'marginal', 'joint'}
    assert not torch.equal(fits['marginal']['adjust.weight'], fits['joint']['adjust.weight'])
    with pytest.raises(ValueError):
        adapt(net, x[:, :96], x[:, :96], 523031, steps=1)
