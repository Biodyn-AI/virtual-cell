"""Visible input contract and independent retrieval for all pairs."""
import numpy as np
import pytest
import torch

from scripts import repeat_percentile_predict as deploy, repeat_percentile_score as score


def test_retrieval_interpolates_predictions_before_ranking():
    rng = np.random.default_rng(42)
    truth = rng.integers(0, 3, (31, 6))
    bank = {k: rng.integers(0, 5, truth.shape)/4 for k in ('a', 'b', 'c')}
    names = score.losses(bank, truth, rng)[0]
    values = deploy.retrieval(bank, truth, names)
    assert values.shape == (6, 6)
    for i, weight in enumerate((.5, .25, .75), start=2):
        blend = weight * bank['a'] + (1.-weight) * bank['b']
        np.testing.assert_allclose(values[:, i], 1-score.retrieval(blend, truth))
    with pytest.raises(ValueError):
        deploy.retrieval(bank, truth, names[::-1])


def test_inference_uses_no_outcome_columns():
    torch.set_num_threads(1)
    nets = {k: [deploy.Network(k).eval() for _ in range(2)] for k in deploy.ARMS}
    visible = np.random.default_rng(31).integers(0, 10, (21, 6))
    p = deploy.neural(nets, visible)
    assert list(p) == ['direct','flat','natural','ordinal']
    assert all(v.shape == (21, 6) for v in p.values())
    np.testing.assert_allclose(p['ordinal'].mean(0), .5, atol=1e-6)
    with pytest.raises(ValueError):
        deploy.neural(nets, np.tile(visible, (1, 2)))
    with pytest.raises(ValueError):
        deploy.neural(nets, -visible)
