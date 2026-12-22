import numpy as np
import pytest
import torch

from scripts.repeat_percentile_align import count_ranks, fit, prepare
from scripts.repeat_percentile_sixteen import count_ranks as numpy_ranks


def test_rank_predictions_match_the_deployed_rule_including_tied_probabilities():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((2, 8, 6, 64)), axis=-1)
    cdf[:, :, 0] = 1.
    cdf[0, 0, 1, 24] = cdf[0, 0, 1, 23] - 1.e-7
    expected = np.stack([numpy_ranks(p) for p in cdf])
    actual = count_ranks(torch.tensor(cdf)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(actual.mean(1), .5, rtol=0., atol=1.e-12)
    with pytest.raises(ValueError):
        count_ranks(torch.tensor(cdf[:, :1]))
    with pytest.raises(ValueError):
        count_ranks(torch.tensor(cdf[..., ::-1].copy()))


def test_gradients_include_other_cells_of_the_same_person_and_marker_only():
    rng = np.random.default_rng(73)
    cdf = np.sort(rng.random((2, 5, 6, 64)), axis=-1)
    prob = torch.tensor(cdf, requires_grad=True)
    count_ranks(prob)[0, 0, 1].backward()
    direction = np.zeros_like(cdf[0])
    direction[1, 1, 17] = 1.e-7
    difference = numpy_ranks(cdf[0]+direction) - numpy_ranks(cdf[0]-direction)
    assert abs(difference[0, 1]) > 1.e-12
    assert prob.grad[0, 1, 1, 17].item() == pytest.approx(difference[0, 1]/2.e-7, abs=1.e-8)
    assert prob.grad[1].count_nonzero() == 0
    assert prob.grad[0, :, [0, 2, 3, 4, 5]].count_nonzero() == 0


def test_reference_and_query_positions_exclude_hidden_query_counts():
    x = torch.arange(2*256*6).view(2, 256, 6).float()
    y = x+10000
    reference, visible, target = prepare(x, y)
    assert reference.shape == (2, 128, 13) and visible.shape == (2, 128, 7)
    for padded, original in ((reference, x[:, :128]), (visible, x[:, 128:])):
        assert padded[:, :, 4].count_nonzero() == 0
        torch.testing.assert_close(padded[:, :, [0, 1, 2, 3, 5, 6]], original)
    torch.testing.assert_close(reference[:, :, 7:], y[:, :128])
    torch.testing.assert_close(target, y[:, 128:])
    changed = y.clone()
    changed[:, 128:] = 0.
    assert all(torch.equal(a, b) for a, b in zip(prepare(x, changed)[:2], (reference, visible)))
    with pytest.raises(ValueError):
        prepare(x, y[:, :128])


def test_matched_training_replays_both_objectives_without_changing_parent():
    calls = []

    class Probe(torch.nn.Linear):
        def forward(self, reference, query):
            calls.append((reference.clone(), query.clone()))
            location = super().forward(query)
            return (torch.linspace(-2., 2., 64)-location.unsqueeze(-1)).sigmoid()

    torch.manual_seed(55)
    parent = Probe(20, 7).eval()
    before = parent.weight.detach().clone()
    x, y = np.random.default_rng(32).integers(0, 9, (2, 4, 256, 6))
    args = parent, x, y, np.array([.6, .4]), np.array([0, 1, 1, 0]), 91
    first = fit(*args, steps=6, batch=2)
    assert len(calls) == 12
    for a, b in zip(calls[::2], calls[1::2]):
        assert all(torch.equal(left, right) for left, right in zip(a, b))
    second = fit(*args, steps=6, batch=2)
    assert not parent.training and parent.weight.grad is None and torch.equal(before, parent.weight)
    assert first.keys() == second.keys() == {'rank', 'count'}
    assert not torch.equal(first['rank']['weight'], first['count']['weight'])
    for name in first:
        assert not torch.equal(first[name]['weight'], before)
        for key in first[name]:
            torch.testing.assert_close(first[name][key], second[name][key], rtol=0., atol=0.)
