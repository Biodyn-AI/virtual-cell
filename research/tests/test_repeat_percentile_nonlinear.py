import numpy as np
import pytest
import torch

from scripts.repeat_percentile_cell_weights import BASE
from scripts.repeat_percentile_nonlinear import context, mask_context, sample, Residual, centered_loss


def fixture():
    rng = np.random.default_rng(16)
    return (rng.random((len(BASE), 100, 6)), rng.random((100, 6, 5)),
            rng.integers(10, size=(100, 6)), rng.random((100, 6)))


def test_features_follow_cell_order_and_are_finite_for_constant_counts():
    p, local, counts, anchor = fixture()
    x = context(p, local, counts, anchor)
    assert x.shape == (100, 6, 45)
    reverse = context(p[:, ::-1], local[::-1], counts[::-1], anchor[::-1])
    np.testing.assert_allclose(reverse, x[::-1], atol=1e-6)
    assert np.isfinite(context(p, local*0, counts*0, anchor)).all()
    with pytest.raises(ValueError):
        context(p[:-1], local, counts, anchor)


def test_permutations_preserve_marker_alignment_and_original_features():
    x = context(*fixture())
    order = np.arange(len(x))[::-1]
    shuffled = mask_context(x, 'shuffled', order)
    np.testing.assert_array_equal(shuffled[:, :, :20], x[:, :, :20])
    np.testing.assert_array_equal(shuffled[:, :, 20:], x[order, :, 20:])
    for name, block in [('no_local', slice(20, 26)), ('no_cell', slice(26, None))]:
        assert np.count_nonzero(mask_context(x, name, order)[:, :, block]) == 0
    with pytest.raises(ValueError):
        mask_context(x, 'shuffled', order*0)


def test_balancing_never_touches_excluded_people():
    sites = {'A': [101, 100], 'B': None, 'C': [96]}
    rng = np.random.default_rng(322)
    for _ in range(10):
        draws = sample(sites, 'B', rng)
        assert [s for s, _, _ in draws] == ['A', 'C']
        for site, i, rows in draws:
            assert len(np.unique(rows)) == len(rows) == 96
            assert rows.min() >= 0 and rows.max() < sites[site][i]
    with pytest.raises(ValueError):
        sample(sites, 'missing', rng)


def test_residual_starts_at_zero_and_loss_ignores_participant_marker_offsets():
    net = Residual()
    features = torch.randn(4, 96, 6, 45)
    pred = net(features)
    assert pred.shape == (4, 96, 6) and torch.count_nonzero(pred) == 0
    y = torch.randn_like(pred)
    a = centered_loss(pred, y)
    b = centered_loss(pred, y + torch.randn(4, 1, 6))
    torch.testing.assert_close(a, b)
    a.backward()
    assert net.output.weight.grad.abs().max().item() > 0
    with torch.no_grad():
        net.output.weight.fill_(100)
        assert torch.max(net(features).abs()) <= .04
