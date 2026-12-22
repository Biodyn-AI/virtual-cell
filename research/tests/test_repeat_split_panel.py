import numpy as np
import pytest

from scripts import repeat_split_panel as panel
from scripts.repeat_surface_score import WIDTHS, GRID


def sample():
    rng = np.random.default_rng(42)
    x = rng.poisson(1, (16, 7))
    y = rng.poisson(3, (16, 6))
    query = rng.poisson(1, (41, 7))
    outcome = rng.poisson(3, (41, 6))
    cdf = np.sort(rng.random((11, 41, 6, 64)), axis=-1)
    return x, y, query, outcome, cdf


def test_independent_weights_recover_exact_component_loss():
    _, _, _, outcome, cdf = sample()
    grams = panel.moments(cdf, outcome)
    weights = np.random.default_rng(17).dirichlet(np.ones(11), size=(2, 6))
    combined = panel.merge(cdf, weights, enforce=False)
    direct = (((combined - (outcome[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean(0)
    expected = np.einsum('tmi,tmij,tmj->m', weights, grams, weights)
    np.testing.assert_allclose(direct, expected, atol=1e-12)
    projected = panel.merge(cdf, weights, enforce=True)
    total = (((projected - (outcome[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean(0)
    assert np.all(total < expected + 1e-6)
    assert np.diff(projected, axis=-1).min() >= 0.


def test_shared_weights_give_an_ordinary_convex_mixture():
    x, y, query, _, cdf = sample()
    weights = np.random.default_rng(5).dirichlet(np.ones(11), size=(1, 6))
    expected = np.einsum('mi,inmg->nmg', weights[0], cdf)
    np.testing.assert_allclose(panel.merge(cdf, weights), expected, atol=1e-7)
    a = panel.features(x, y, query, cdf)
    b = panel.features(x[::-1], y[::-1], query[::-1], cdf[:, ::-1])
    np.testing.assert_allclose(a, b, atol=1e-12)
    assert np.isfinite(panel.features(0*x, 0*y, 0*query, cdf)).all()
    with pytest.raises(ValueError):
        panel.features(x[:15], y, query, cdf)


def test_separate_fit_learns_opposite_component_preferences():
    z = np.ones((3, 6, 1))
    gram = np.broadcast_to(np.eye(11), (3, 2, 6, 11, 11)).copy()
    gram[:, 0, :, 0, 0] = 0.
    gram[:, 1, :, 1, 1] = 0.
    fits = panel.train(z, gram, np.array([.25, .25, .5]))
    assert set(fits) == {'fixed', 'fixed_split', 'shared', 'split'}
    weights = panel.weights(z[0], fits['split'])
    assert weights[0, :, 0].min() > .9
    assert weights[1, :, 1].min() > .9
    assert panel.weights(z[0], fits['shared']).shape == (1, 6, 11)
