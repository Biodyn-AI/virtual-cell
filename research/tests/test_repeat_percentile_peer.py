"""Enumerate the comparison head directly, including self-pairs and repeated peers."""
import math

import pytest
import torch

from scripts.repeat_percentile_learning import Network
from scripts.repeat_percentile_peer import Peer


@pytest.fixture
def sample():
    torch.set_num_threads(1)
    torch.manual_seed(322)
    x = torch.randint(0, 9, (2, 5, 6)).float()
    x[0, 1] = x[0, 2]
    y = torch.randint(0, 3, x.shape).float()
    peers = torch.tensor([[2, 1, 1], [4, 3, 0]])
    return Peer(), x, y, peers


def oracle(model, x, y, peers, interaction):
    features = model.components(x)
    estimates, losses = [], []
    for b in range(len(x)):
        person = []
        for i in range(x.size(1)):
            scores = []
            a, t, u, v = features[b, i].unbind(-1)
            for j in peers[b]:
                other, tie, left, right = features[b, j].unbind(-1)
                d = a - other
                if interaction:
                    d = d + (u * right - v * left)
                logits = torch.stack((d, -d, t + tie), 1)
                prob = logits.softmax(-1)
                scores.append(prob[:, 0] + .5 * prob[:, 2])
                labels = torch.where(y[b, i] > y[b, j], 0,
                                     torch.where(y[b, i] < y[b, j], 1, 2))
                losses.append(torch.nn.functional.cross_entropy(logits, labels))
            person.append(torch.stack(scores).mean(0))
        estimates.append(torch.stack(person))
    comparison = y[:, :, None] - y[:, None, :]
    midpoint = ((comparison > 0) + .5 * (comparison == 0)).mean(2)
    forecast = torch.stack(estimates)
    return forecast, (forecast - midpoint).square().mean() + .01 * torch.stack(losses).mean()


def test_encoder_initialization_matches_direct():
    torch.manual_seed(17)
    old = Network("direct")
    torch.manual_seed(17)
    model = Peer()
    for key, value in old.state_dict().items():
        if not key.startswith("end."):
            assert torch.equal(value, model.state_dict()[key])


@pytest.mark.parametrize("interaction", [True, False])
def test_chunked_all_peers_match_ordered_pairs(sample, interaction):
    model, x, y, _ = sample
    all_cells = torch.arange(x.size(1)).expand(len(x), -1)
    expected, _ = oracle(model, x, y, all_cells, interaction)
    for size in (1, 3, 128):
        prediction = model(x, chunk=size, interaction=interaction)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=2e-7)
        torch.testing.assert_close(prediction.mean(1), torch.full((2, 6), .5))
        assert ((prediction >= 0) & (prediction <= 1)).all()
    torch.testing.assert_close(prediction[0, 1], prediction[0, 2])
    torch.testing.assert_close(prediction[1:].flip(1), model(x[1:].flip(1), interaction=interaction))


@pytest.mark.parametrize("interaction", [True, False])
def test_sampled_objective_and_all_gradients(sample, interaction):
    model, x, y, peers = sample
    _, expected = oracle(model, x, y, peers, interaction)
    actual = model.objective(x, y, peers, interaction=interaction)
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-8)
    grads = torch.autograd.grad(actual, model.parameters())
    reference = torch.autograd.grad(expected, model.parameters())
    for grad, target in zip(grads, reference):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, target, atol=1e-7, rtol=1e-5)
    pair_gradient = grads[-2].view(6, 4, -1)[:, 2:]
    assert bool(torch.count_nonzero(pair_gradient)) == interaction


def test_flat_scores_tie_and_extreme_logits(sample):
    model, x, y, peers = sample
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert torch.equal(model(x), torch.full_like(x, .5))
        cost = model.objective(x, torch.zeros_like(y), peers)
        assert float(cost) == pytest.approx(.01 * math.log(3))
        model.end[-1].bias.view(6, 4)[:, 1] = 1000.
        assert torch.equal(model(x), torch.full_like(x, .5))
        assert torch.isfinite(model.objective(x, y, peers))


def test_identical_cells_have_exact_half_credit(sample):
    model, x, _, _ = sample
    with torch.no_grad():
        same = x[:, :1].expand(-1, 2, -1)
        for bias in (-3., -.3, 0., 1., 10.):
            model.end[-1].bias.view(6, 4)[:, 1] = bias
            assert torch.equal(model(same), torch.full_like(same, .5))


def test_bad_axes_and_indices(sample):
    model, x, y, peers = sample
    for bad in (peers.float(), peers[:1], peers[:, :0], peers - 1, peers + 1):
        with pytest.raises(ValueError):
            model.objective(x, y, bad)
    with pytest.raises(ValueError):
        model(x, chunk=0)
    with pytest.raises(ValueError):
        model(x[:, :, :5])
    with pytest.raises(ValueError):
        model.objective(x, y[:1], peers)
