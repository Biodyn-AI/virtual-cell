"""The learned correction must use only matched reference cells."""
import numpy as np
import pytest
import torch

from scripts import repeat_five_rank as model


def test_controls_and_filtering():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 40, (5, 256, 6))
    y = rng.integers(0, 40, (5, 256, 6))
    names = ['MGB-1', 'P3_S1', 'AA-0', 'BB-2', 'AA-1']
    a, b, weight = model.training(x, y, names, np.array([.25, .25, .10, .20, .20]))
    np.testing.assert_array_equal(a, x[2:, :, [0, 1, 2, 4, 5]])
    np.testing.assert_array_equal(b, y[2:])
    np.testing.assert_allclose(weight, [1/6, 1/2, 1/3])


def test_solve_against_independent_lstsq():
    rng = np.random.default_rng(36504)
    z = rng.normal(size=(2, 6, 19, 4))
    z[1, 1, :, 3] = 0.
    residual = rng.normal(size=(2, 8, 6))
    actual = model.update(torch.tensor(z), torch.tensor(residual), 1.3).numpy()
    for i, j in np.ndindex(2, 6):
        x, q = z[i, j, :8], z[i, j, 8:]
        a = np.vstack([x-x.mean(0), np.sqrt(1.3)*np.eye(4)])
        b = np.r_[residual[i, :, j], np.zeros(4)]
        expected = (q-q.mean(0)) @ np.linalg.lstsq(a, b, rcond=None)[0]
        np.testing.assert_allclose(actual[i, :, j], expected, atol=1e-12)


def test_changes_with_reference_assignment_not_cell_order():
    torch.manual_seed(8)
    net = model.RankNet().double()
    x = torch.randint(0, 12, (2, 52, 5)).double()
    y = torch.randint(0, 18, (2, 16, 6)).double()
    estimate, start = net(x, y)
    assert estimate.shape == start.shape == (2, 36, 6)
    assert not torch.allclose(estimate, start)
    assert not torch.allclose(estimate, net(x, y.flip(1))[0])
    reversed_x = torch.cat([x[:, :16].flip(1), x[:, 16:].flip(1)], dim=1)
    reverse, base = net(reversed_x, y.flip(1))
    torch.testing.assert_close(estimate, reverse.flip(1), atol=1e-10, rtol=0.)
    torch.testing.assert_close(start, base.flip(1), atol=1e-10, rtol=0.)
    estimate.square().sum().backward()
    assert net.map.weight.grad.abs().max().item() > 0
    with pytest.raises(ValueError):
        net(x[:, :, :4], y)


def test_matched_direct_does_not_consult_paired_measurements():
    torch.manual_seed(73)
    x = torch.randint(0, 12, (1, 36, 5)).float()
    y = torch.randint(0, 12, (1, 12, 6)).float()
    net = model.RankNet(conditional=False)
    direct, start = net(x, y)
    assert torch.equal(direct, start) and torch.equal(direct, net(x, y*0)[0])


def test_training_repeats_and_uses_matching_starts():
    rng = np.random.default_rng(98)
    x = rng.integers(0, 16, size=(4, 256, 5))
    y = rng.integers(0, 16, size=(4, 256, 6))
    args = (x, y, np.full(4, .25), 197)
    fits = [model.train(*args, steps=3, batch=2, averaging=2, period=1) for _ in range(2)]
    for key in ('direct', 'conditioned'):
        for name, value in fits[0][key].items():
            assert torch.equal(value, fits[1][key][name]) and torch.isfinite(value).all()
    assert not torch.equal(fits[0]['direct']['start.weight'], fits[0]['conditioned']['start.weight'])
