import numpy as np
import pytest
import torch

from scripts.repeat_percentile_learning import Network
from scripts.repeat_percentile_ridge import Ridge, fit, local
from scripts.repeat_percentile_sixteen import features


def test_weighted_solver_matches_augmented_least_squares_with_free_intercept():
    rng = np.random.default_rng(16)
    z = rng.normal(size=(2, 6, 155, 7))
    residual = rng.normal(size=(2, 6, 128))
    weights = rng.uniform(.25, 4., size=residual.shape)
    actual = local(*map(torch.tensor, (z, residual, weights))).numpy()
    for i, j in np.ndindex(2, 6):
        x = np.column_stack((np.ones(155), z[i, j]))
        w = np.sqrt(weights[i, j])
        design = np.vstack((w[:, None]*x[:128], np.eye(8)[1:]))
        values = np.r_[w*residual[i, j], np.zeros(7)]
        coef = np.linalg.lstsq(design, values, rcond=None)[0]
        np.testing.assert_allclose(actual[i, j], x[128:] @ coef, atol=1e-11, rtol=0.)


def example():
    torch.manual_seed(65)
    base = Network('direct').eval()
    x = torch.randint(0, 7, (2, 171, 6)).float()
    y = torch.randint(0, 5, (2, 128, 6)).float()
    return base, x, y


def test_different_person_or_order_cannot_change_forecast_and_ties_are_symmetric():
    base, x, y = example()
    model = Ridge()
    estimate = model(*features(base, x), y)
    assert estimate.shape == (2, 43, 6) and estimate.min() >= 0 and estimate.max() <= 1
    ref, query = torch.randperm(128), torch.randperm(43)
    order = torch.cat((ref, query+128))
    replay = model(*features(base, x[:1, order]), y[:1, ref])
    torch.testing.assert_close(replay, estimate[:1, query], atol=2.e-6, rtol=0.)
    for level in (0., 1., 750.):
        same = model(*features(base, torch.full_like(x, level)), y)
        torch.testing.assert_close(same, torch.full_like(estimate, .5), atol=2.e-6, rtol=0.)


def test_weight_gradient_reaches_only_the_new_model_and_references_are_required():
    base, x, y = example()
    model = Ridge()
    p, z = features(base, x)
    with pytest.raises(ValueError):
        model(p, z, torch.cat([y, x[:, 128:]], dim=1))
    with pytest.raises(ValueError):
        model(p[:, :129], z[:, :129], y)
    estimate = model(p, z, y)
    assert not torch.allclose(estimate, model(p, z, y.roll(1, 1)))
    estimate.square().mean().backward()
    assert model.output.weight.grad.reshape(6, -1, 64)[:, -1].abs().sum() > 0
    assert all(v.grad is None for v in base.parameters())


def test_same_seed_replays_both_regimes_and_block_draws():
    base, _, _ = example()
    rng = np.random.default_rng(19)
    x, y = rng.integers(0, 9, (2, 4, 256, 6))
    args = base, x, y, np.array([.6, .4]), np.array([0, 1, 1, 0]), 91
    first, a = fit(*args, steps=6, batch=2)
    second, b = fit(*args, steps=6, batch=2)
    np.testing.assert_array_equal(a, b)
    assert a.sum() == 12 and first.keys() == second.keys() == {'uniform', 'weighted'}
    for name in first:
        for key in first[name]:
            torch.testing.assert_close(first[name][key], second[name][key], rtol=0., atol=0.)
