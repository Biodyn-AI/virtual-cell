import numpy as np
import pytest

from scripts import repeat_panel_kernel as model
from scripts.repeat_surface_score import GRID


def sample():
    rng = np.random.default_rng(16)
    x = rng.integers(10, size=(128, 7))
    y = rng.integers(10, size=(128, 6))
    query = rng.integers(10, size=(12, 7))
    forecast = np.sort(rng.random((12, 6, 64)), axis=2)
    ref = np.sort(rng.random((2, 128, 6, 64)), axis=3)
    return (x, y, query, {k: forecast for k in model.SOURCES}, ref)


def test_centered_smoother_matches_individual_solves():
    x, y, query, field, ref = sample()
    raw = y[..., None] <= GRID[:-1]
    residual = raw - ref[0]
    rng = np.random.default_rng(44)
    k = rng.random((140, 10))
    gram = k @ k.T
    result = model.smooth(gram, residual)
    expected = []
    for j in range(6):
        w = np.linalg.solve(gram[:128, :128] + 8*np.eye(128), residual[:, j] - residual[:, j].mean(0))
        v = gram[128:, :128] @ w
        expected.append(v - v.mean(0))
    np.testing.assert_allclose(result, np.stack(expected, 1), atol=1e-12)
    assert np.abs(model.smooth(gram, np.ones_like(residual))).max() < 1e-14


def test_reorder_paired_rows_and_ties():
    x, y, query, field, ref = sample()
    order = np.random.default_rng(88).permutation(128)
    base, terms = model.design(x, y, query, field, ref)
    _, reordered = model.design(x[order], y[order], query, field, ref[:, order])
    for key in terms:
        np.testing.assert_allclose(terms[key], reordered[key], atol=1e-11)
        assert not key.startswith('expert_')
    _, constant = model.design(x*0, y*0, query*0, field, ref*0)
    assert all(np.isfinite(term).all() for term in constant.values())
    with pytest.raises(ValueError):
        model.design(x[:16], y[:16], query, field, ref)


def test_training_excludes_held_site_and_predicts_valid_cdf():
    x, y, q, field, ref = sample()
    base, terms = model.design(x, y, q, field, ref)
    names, gram = model.moments(base, terms, y[:len(q)])
    records = {site: np.stack([gram]) for site in 'ABCD'}
    fitted = model.fit(names, records, omit='A')
    records['A'][:] = 0
    assert fitted == model.fit(names, records, omit='A')
    assert list(fitted) == list(model.ARMS)
    assert 'kernel_profile' in fitted['kernel']
    assert all(not k.startswith('kernel_') for k in fitted['local'])
    for coeff in fitted.values():
        p = model.apply(base, terms, coeff)
        assert p.dtype == np.float32
        assert p.min() >= 0 and p.max() <= 1 and np.diff(p).min() >= -1e-6
