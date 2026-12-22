import numpy as np
import pytest

from scripts import repeat_reduced_model as model
from scripts.repeat_adaptive_panel import moments
from scripts.repeat_surface_score import GRID, WIDTHS


def packet():
    rng = np.random.default_rng(16)
    x, y, query = [rng.poisson(2, s) for s in ((16, 7), (16, 6), (11, 7))]
    bank = {k: np.sort(rng.random((11, 6, 64)), axis=-1) for k in model.EXPERTS}
    fits = {k: rng.normal(size=(size, len(bank))).tolist() for k, size in model.COLUMNS.items()}
    return x, y, query, bank, dict(experts=list(bank), fits=fits)


def test_nested_features_use_only_allowed_rows():
    x, y, query, bank, record = packet()
    cdf = np.stack(list(bank.values()))
    z = model.features(x, y, query, cdf)
    assert z.shape == (11, 6, 24)
    np.testing.assert_array_equal(z[..., 0], 1)
    np.testing.assert_array_equal(z[..., 1:7], np.broadcast_to(np.eye(6), (11, 6, 6)))
    np.testing.assert_allclose(z[..., 7], ((np.vstack((x, query)) == 0).mean() - .2) * 4)
    assert np.isfinite(model.features(0*x, 0*y, 0*query, cdf)).all()
    with pytest.raises(ValueError):
        model.predict(x[:15], y, query, bank, record)
    with pytest.raises(ValueError):
        model.predict(x, y, query, bank, {**record, 'experts': list(reversed(bank))})
    with pytest.raises(ValueError):
        model.predict(x, y, query, {**bank, 'shape': -cdf[0]}, record)


def test_query_permutation_and_explicit_mixture_loss():
    x, y, query, bank, record = packet()
    original = model.predict(x, y, query, bank, record)
    reverse = model.predict(x, y, query[::-1], {k: v[::-1] for k, v in bank.items()}, record)
    cdf = np.stack(list(bank.values()))
    z = model.features(x, y, query, cdf)
    gram = moments(cdf, y[:len(query)])
    for name, estimate in original.items():
        np.testing.assert_array_equal(estimate, reverse[name][::-1])
        assert estimate.dtype == np.float32
        logits = z[..., :model.COLUMNS[name]] @ record['fits'][name]
        weights = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        explicit = sum(weights[..., i, None] * v for i, v in enumerate(bank.values()))
        np.testing.assert_allclose(estimate, explicit, atol=1e-7)
        loss = ((explicit - (y[:len(query), :, None] <= GRID[:-1])) ** 2) @ WIDTHS
        np.testing.assert_allclose(loss, np.einsum('...i,...ij,...j->...', weights, gram, weights))


def test_fit_downweights_bad_experts_in_each_control():
    x, y, query, bank, _ = packet()
    panel = np.zeros_like(np.stack(list(bank.values())))
    panel[0] = 1
    z = model.features(x, y, query, panel)
    gram = moments(panel, np.zeros((len(query), 6)))
    row_mass = np.ones(66) / 66
    for name, width in model.COLUMNS.items():
        coef = np.array(model.fit(z.reshape(66, -1), gram.reshape(66, 10, 10), row_mass, name))
        assert coef.shape == (width, 10)
        assert np.min(model.combine(z, panel, coef)) > .95
