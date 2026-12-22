import numpy as np
import pytest
import torch

from scripts.repeat_percentile_decile import membership
from scripts.repeat_percentile_screen import CUTS, TOP, outcomes, screen_loss, screen_score, fit


def test_uniform_ties_use_fraction_of_interval():
    y = torch.randint(0, 5, (3, 73, 6), generator=torch.Generator().manual_seed(7))
    y[0, :, 3] = 9
    truth = outcomes(y)
    assert truth.shape == (3, 73, 6, 15)
    np.testing.assert_allclose(truth[..., TOP], membership(y.numpy().transpose(0, 2, 1))
                               .transpose(0, 2, 1), atol=1e-6)
    for j, c in enumerate(CUTS):
        np.testing.assert_allclose(truth[..., j].mean(1), 1-c, atol=1e-6)
    assert torch.all(truth.diff(dim=-1) <= 0)


def test_ties_match_direct_count_and_cell_permutations():
    y = torch.arange(20).reshape(1, -1, 1).expand(1, -1, 6).clone()
    y[:, -4:] = 20
    labels = outcomes(y)
    assert torch.allclose(labels[:, -4:, :, TOP], torch.tensor(.5))
    assert torch.equal(outcomes(y.flip(1)), labels.flip(1))
    with pytest.raises(ValueError):
        outcomes(y[:, :, :-1])


def test_nested_likelihood_and_score_match_manual_sums():
    logits = torch.randn(2, 32, 6, 16, dtype=torch.float64, requires_grad=True)
    truth = outcomes(torch.randint(0, 8, (2, 32, 6))).double()
    probabilities = logits.softmax(-1)
    above = torch.stack([probabilities[..., j+1:].sum(-1) for j in range(15)], -1)
    expected = -(truth*above.log() + (1-truth)*(-above).log1p())
    torch.testing.assert_close(screen_score(logits), above[..., TOP])
    torch.testing.assert_close(screen_loss(logits, truth, single=True), expected[..., TOP].mean())
    torch.testing.assert_close(screen_loss(logits, truth), .5*(expected.mean()+expected[..., TOP].mean()))
    large = logits * 2000.
    loss = screen_loss(large, truth)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_training_reproduces_matched_draws_and_starts():
    rng = np.random.default_rng(42)
    x, y = rng.integers(0, 20, size=(2, 3, 256, 6))
    args = (x, y, np.array([.5, .5]), np.array([0, 1, 0]), 67)
    net, uses = fit(*args, steps=4, batch=2)
    replay, again = fit(*args, steps=4, batch=2)
    np.testing.assert_array_equal(uses, again)
    assert uses.sum() == 8
    assert list(net) == ['single', 'natural_screen', 'sorted_screen', 'screen']
    for name in net:
        for key in net[name]:
            assert torch.equal(net[name][key], replay[name][key])
    assert not torch.equal(net['single']['end.1.weight'], net['screen']['end.1.weight'])
