"""Numerical and participant-exclusion checks for the pooled distribution forests."""
import numpy as np
import pytest

from scripts import repeat_panel_forest as model
from scripts.repeat_surface_score import GRID, WIDTHS


def arrays():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(512, 74))
    p = np.sort(rng.uniform(size=(512, 7, len(WIDTHS))), axis=-1)
    y = rng.integers(0, 40, size=(512, 7))
    return x, p, y


def test_principal_coordinates_use_weighted_loss():
    _, p, _ = arrays()
    residual = p[:5]-.5
    basis = model.components(residual)
    assert basis.shape == (7, 64, 8)
    for j in range(7):
        a = residual[:, j]*np.sqrt(WIDTHS)
        np.testing.assert_allclose(a @ basis[j] @ basis[j].T, a, atol=1e-12)


def test_exclude_complete_people(monkeypatch):
    x, p, y = arrays()
    seen = []
    def record(features, baseline, counts, *, trees):
        seen.append(features[:, 0])
        return None
    def estimates(fit, q, initial):
        assert not np.isin(q[:, 0], seen[-1]).any()
        return np.stack([initial]*6)
    monkeypatch.setattr(model, 'fit', record)
    monkeypatch.setattr(model, 'predict', estimates)
    grams, rhs, error = model.validate(x, p, y, trees=2)
    assert len(seen) == 4 and all(len(group) == 384 for group in seen)
    for i, group in enumerate(seen):
        np.testing.assert_array_equal(group, x[np.arange(512)//128 != i, 0])
    truth = (y[:, :, None] <= GRID[:-1])-p
    np.testing.assert_allclose(error, np.mean(truth**2 @ WIDTHS, axis=0))
    assert np.count_nonzero(grams) == np.count_nonzero(rhs) == 0


def test_leaf_distribution_matches_full_training_average():
    x, p, y = arrays()
    bank = model.fit(x[:12], p[:12], y[:12], trees=2)
    direct = model.predict(bank, x[12:16], p[12:16])[-1]
    reference = np.mean(y[:12, :, None] <= GRID[:-1], axis=0)
    np.testing.assert_allclose(direct, np.broadcast_to(reference, direct.shape))


def test_monotonicity_reordering_and_weight_controls():
    x, p, y = arrays()
    stats = model.validate(x, p, y, trees=2)
    weights = model.coefficients(*stats)
    assert weights.shape == (13, 7, 6)
    assert weights.min() >= 0 and weights.sum(-1).max() <= 1+1e-12
    np.testing.assert_array_equal(weights[:6, 0], np.eye(6))
    assert np.count_nonzero(weights[-3, :, -1]) == 0
    assert np.count_nonzero(weights[-2, :, :4]) == 0
    bank = model.fit(x, p, y, trees=2)
    left = model.apply(bank, weights, x[:9], p[:9])
    right = model.apply(bank, weights, x[:9][::-1], p[:9][::-1])
    assert tuple(left) == model.METHODS and len(left) == 13
    for k, v in left.items():
        assert v.min() >= 0 and v.max() <= 1 and np.diff(v, axis=-1).min() >= 0
        np.testing.assert_allclose(v, right[k][::-1], atol=2e-12, rtol=0.)
    observed = np.asarray(list(left.values()))[:6]
    for j in range(7):
        w = weights[-1, j]
        expected = (1-w.sum())*p[:9, j]+sum(w[i]*observed[i, :, j] for i in range(6))
        np.testing.assert_allclose(left['panel_forest'][:, j], expected, atol=1e-12)


def test_invalid_packet_cannot_enter_reference_fit():
    x, p, y = arrays()
    with pytest.raises(ValueError):
        model.validate(x[:-1], p[:-1], y[:-1])
    with pytest.raises(ValueError):
        model.validate(x, p[:, :, ::-1], y)
