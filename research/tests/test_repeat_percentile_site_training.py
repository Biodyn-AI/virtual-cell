"""Only the reference bank may enter adaptation, with paired episodes across losses."""
import numpy as np
import pytest
import torch

from scripts.repeat_percentile_site_training import adapt, episode, combine


def panel():
    x = torch.arange(3*128*6).view(3, 128, 6).float()
    return x, x + 5000


def test_disjoint_reference_subsets_and_hidden_slot():
    x, y = panel()
    torch.manual_seed(9)
    ref, visible, truth = episode(x, y, 4)
    assert ref.shape == (4, 64, 13)
    assert visible.shape == (4, 64, 7)
    assert truth.shape == (4, 64, 6)
    assert not ref[:, :, 4].any() and not visible[:, :, 4].any()
    assert torch.equal(truth-5000, visible[:, :, [0, 1, 2, 3, 5, 6]])
    assert torch.equal(ref[:, :, 7:]-5000, ref[:, :, [0, 1, 2, 3, 5, 6]])
    for r, q in zip(ref, visible):
        rows = torch.cat((r[:, 0], q[:, 0]))/6
        assert rows.unique().numel() == 128 and (rows//128).unique().numel() == 1


def test_reproducible_matched_updates_leave_initial_weights_unchanged():
    calls = []

    class Probe(torch.nn.Linear):
        def forward(self, ref, query):
            calls.append((ref.clone(), query.clone()))
            return (torch.linspace(-2., 2., 64)-super().forward(query).unsqueeze(-1)).sigmoid()

    rng = np.random.default_rng(77)
    x, y = rng.integers(0, 8, size=(2, 3, 128, 6))
    net = Probe(20, 7).eval()
    before = net.weight.detach().clone()
    a = adapt(net, x, y, 11, steps=4)
    b = adapt(net, x, y, 11, steps=4)
    assert torch.equal(before, net.weight) and not net.training
    assert len(calls) == 16
    for first, second in zip(calls[::2], calls[1::2]):
        assert all(torch.equal(i, j) for i, j in zip(first, second))
    for k in ('rank', 'count'):
        assert torch.equal(a[k]['weight'], b[k]['weight'])
        assert not torch.equal(a[k]['weight'], before)
    assert not torch.equal(a['rank']['weight'], a['count']['weight'])
    for invalid in [x[:, :127], x[:1], x.astype(float), x-40]:
        with pytest.raises(ValueError):
            adapt(net, invalid, invalid, 11, steps=1)


def test_combination_requires_identical_query_shapes():
    p = np.full((2, 6), .4)
    np.testing.assert_allclose(combine(p, p/2, 2*p), .45)
    with pytest.raises(ValueError):
        combine(p, p[:1], p)
    with pytest.raises(ValueError):
        combine(p, p, p*4)
