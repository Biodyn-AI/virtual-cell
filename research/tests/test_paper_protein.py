"""Small direct calculations for the retrospective antibody audit."""

import itertools

import numpy as np
import pytest

from scripts import paper_protein as study


def test_loss_components_agree_with_explicit_shuffles_and_constant_assignment():
    predictions = np.array([[[0.1, 0.2]], [[0.5, 0.7]], [[0.8, 0.9]]])
    observed = np.array([[[0.0, 0.0]], [[1.0, 1.0]], [[0.0, 1.0]]])
    weights = np.array([1.0, 3.0])

    def loss(cdf):
        return (np.square(cdf - observed).mean(0) @ weights).item()

    scores = study.measure(predictions, observed, weights)[0]
    shuffled = [loss(predictions[list(p)]) for p in itertools.permutations(range(3))]
    np.testing.assert_allclose(scores[0], loss(predictions))
    np.testing.assert_allclose(scores[1] + scores[2], scores[0])
    np.testing.assert_allclose(scores[3], loss(predictions.mean(0)))
    np.testing.assert_allclose(scores[4], np.mean(shuffled))
    np.testing.assert_allclose(scores[5], 100 * (0.4 / 3 + 0.2) / 4)


def test_constant_forecast_preserves_all_losses():
    observed = np.array([[[1.0, 1.0]], [[0.0, 0.0]]])
    forecast = np.full_like(observed, 0.5)
    scores = study.measure(forecast, observed, np.array([0.5, 0.5]))
    np.testing.assert_allclose(scores, [[0.25, 0, 0.25, 0.25, 0.25, 0]])


def test_bad_ids_or_reference_overlap_are_rejected():
    query = np.arange(768)
    references = np.arange(768, 896)
    study.verify_ids(query, references, query)
    with pytest.raises(ValueError):
        study.verify_ids(query, references, query[::-1])
    with pytest.raises(ValueError):
        study.verify_ids(query, references - 1, query)


def test_check_fixed_leader_and_omit_each_marker():
    # Leaving out the first marker overturns the positive aggregate.
    paired = np.array([[[1.0, 3.0], [1.0, 2.0]], [[2.0, 2.0], [2.0, 2.0]]])
    summary = study.influence(paired)
    assert summary["better_marker_histogram"] == [0, 2, 0]
    assert summary["better_donors"] == 1
    assert summary["leave_marker_pct"] == pytest.approx([-25, 50])
    assert summary["leave_donor_range_pct"] == pytest.approx([0, 25])


def test_simultaneous_band_uses_all_columns_of_each_paired_draw():
    draws = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    limits = study.simultaneous(draws.mean(0), draws)
    np.testing.assert_allclose(limits, [[1.0, 3.0], [2.0, 6.0]])


def test_paired_resampling_preserves_marker_correlations_and_constants():
    # If two losses are proportional per person, every paired draw has the same gain.
    donor = np.arange(1, 5, dtype=float)
    loss = np.stack((donor / 2, donor, 3 * donor), axis=1)
    values = np.broadcast_to(loss[:, :, None, None], (4, 3, 7, 6)).copy()
    values[:, :, :, 3] *= 2
    values[:, :, :, 4] *= 3
    draws = study.resample(values, np.random.default_rng(42), 70)
    np.testing.assert_allclose(draws["gain_vs_pair_pct"], 50)
    np.testing.assert_allclose(draws["gain_vs_own_mean_pct"], 50)
    np.testing.assert_allclose(draws["gain_vs_shuffle_pct"], 100 * 2 / 3)
    np.testing.assert_allclose(draws["gain_vs_reference_pct"], 100 * 5 / 6)
    assert draws["marker_pct"].shape == (70, 7)
    np.testing.assert_allclose(draws["marker_pct"], 50)


def test_archive_winner_check_rejects_mismatched_comparator():
    losses = np.array([[0.15, 0.12, 0.09], [0.10, 0.20, 0.09]])
    saved = {
        "winner": "a",
        "loss": ".09",
        "rival_loss": ".125",
        "donors_favoring_nominee": "2",
        "rank": "1",
        "gain_pct": "28",
    }
    assert study.verify_rival(losses, ["a", "b", "population"], saved)["winner"] == "a"
    with pytest.raises(ValueError):
        study.verify_rival(losses, ["b", "a", "population"], saved)


def test_simultaneous_band_rejects_a_fixed_contrast():
    with pytest.raises(ValueError):
        study.simultaneous(np.array([1.0, 2.0]), np.tile([1.0, 2.0], (100, 1)))


def test_pooled_gain_is_equal_site_average_of_local_pct():
    # A site on a larger loss scale has equal influence, even if its raw loss is higher.
    def site_values(values):
        raw = np.broadcast_to(np.array(values)[None, :, None], (1, 3, 6))
        return study.contrasts(raw, np.array([values[:1]]), np.array([values[1:2]]))

    sites = [site_values([1.0, 2.0, 4.0]), site_values([95.0, 100.0, 120.0])]
    observed = study.equal_site_mean(sites)
    summary = study.summarize(observed, observed)
    assert summary["gain_vs_pair_pct"]["estimate"] == pytest.approx((50 + 5) / 2)
    assert summary["population_loss"]["estimate"] == 48
    assert summary["pair_loss"]["estimate"] == 51


def test_public_maximum_respects_all_rivals_and_markers():
    # Direct resampling over a small, deliberately interdependent comparison set.
    diff = np.array(
        [[[1.0, 2.0], [2.0, 4.0]], [[2.0, -2.0], [3.0, 1.0]], [[3.0, 4.0], [0.0, 2.0]]]
    )
    sample = np.array([[0, 0, 0], [1, 0, 1], [1, 2, 0], [2, 2, 0]])
    weights = np.array([np.bincount(s, minlength=3) / 3 for s in sample])
    mean, se, maximum = study.public_deviations(diff, weights)
    np.testing.assert_allclose(mean, diff.mean(0))
    np.testing.assert_allclose(se, diff.std(0) / np.sqrt(3))
    expected = [np.max(np.abs(diff[s].mean(0) - mean) / se) for s in sample]
    np.testing.assert_allclose(maximum, expected, atol=1e-14)
