import numpy as np
import pytest

from vhcell.rna_retention import fit_retention, predict_retention


def test_abundance_can_reduce_the_weight_of_noisy_early_observations():
    rng = np.random.default_rng(98)
    early, prior = rng.normal(size=(2, 600))
    rank = np.repeat([0.1, 0.9], 300)
    target = np.where(rank < 0.5, 0.25 * early + prior, 1.4 * early + 0.1 * prior) + 0.3
    weights = fit_retention(early, prior, rank, target)
    forecasts = predict_retention(early, prior, rank, weights)
    assert np.abs(forecasts - target).mean() < 0.015
    assert 0 < weights[0] < weights[1]
    assert weights[2] > weights[3] >= 0


def test_predictions_interpolate_at_midrank_and_saturate_at_both_ends():
    estimates = predict_retention(np.ones(5), np.ones(5), [0, .25, .5, .75, 1], [.2, 1.2, .5, .1, .2])
    np.testing.assert_allclose(estimates, [.9, .9, 1.2, 1.5, 1.5])


def test_constant_rank_and_missing_external_information_remain_finite():
    early = np.arange(30, dtype=float) / 10 - 1
    prior = np.zeros(30)
    rank = np.full(30, .5)
    y = .4 * early
    weights = fit_retention(early, prior, rank, y, varying=False)
    assert weights[0] == weights[1] and weights[2] == weights[3]
    assert np.max(abs(predict_retention(early, prior, rank, weights) - y)) < .005
    with pytest.raises(ValueError):
        fit_retention(early, prior, rank, np.full(30, np.nan))
