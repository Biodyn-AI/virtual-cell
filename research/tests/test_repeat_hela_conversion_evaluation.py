import numpy as np
import pytest

from repeat_hela_conversion_evaluation import (
    aggregate_counts, bounded_comparisons, common_bootstrap, culture_resamples, mean_ranks,
)


def test_counts_pool_by_bases_and_keep_zero_coverage_missing():
    # The second culture is deeper, so averaging its fraction with the first is incorrect.
    counts = np.array([[[1, 2, 1, 1], [1, 8, 1, 1]], [[0, 0, 0, 1], [0, 0, 0, 1]]])
    np.testing.assert_equal(aggregate_counts(counts), [0.2, np.nan])
    counts[0, 0, 2] = 3
    with pytest.raises(ValueError):
        aggregate_counts(counts)


def test_bounds_use_forecast_ranges_and_signed_difference_with_ties():
    truth = np.zeros(3)
    values = np.array([[0, .1, 0], [0, .2, 0], [0, .3, 0]])
    alpha = .05
    report = bounded_comparisons(truth, values, ["ours", "other", "duplicate"], 0, [0, 0, 1], alpha)
    independent = .2 - np.sqrt(2 * np.log(1 / alpha) * .14) / 3
    blocked = .2 - np.sqrt(2 * np.log(1 / alpha) * (.3**2 + .3**2)) / 3
    assert report["other"]["gene_lower"] == pytest.approx(independent)
    assert report["other"]["chromosome_lower"] == pytest.approx(blocked)
    assert report["duplicate"] == {"gain": 0, "gene_lower": 0, "chromosome_lower": 0}
    assert mean_ranks([.1, .2, .2, .3]) == [1, 2, 2, 4]


def test_common_bootstrap_accepts_the_registered_family_tail():
    truth = np.zeros(3)
    forecast = np.array([[0., 0.], [0., .3], [0., 1.]])
    summary = common_bootstrap([truth, truth], [forecast, forecast], 0, 2048, 11, alpha=.5)
    assert summary["joint_minimum"]["family_lower"] == pytest.approx((.3+1)/3)


def test_common_bootstrap_shares_genes_and_reselects_the_opponent():
    # Each lab has an equal-MAE rival; as shared draws favor one lab the other loses.
    truth = np.zeros(2)
    a = np.array([[.25, 0., .45], [.25, .6, .05]])
    b = a[::-1]
    observed = common_bootstrap([truth, truth], [a, b], 0, 2048, 11)
    rng = np.random.default_rng(11)
    weights = rng.multinomial(2, [.5, .5], size=2048)
    site_gains = [(weights @ (v[:, 1:] - v[:, :1]) / 2).min(axis=1) for v in (a, b)]
    np.testing.assert_allclose(observed["joint_minimum"]["ordinary"],
                               np.quantile(np.minimum(*site_gains), [.025, .975]))
    for actual, expected in zip(observed["sites"], site_gains):
        np.testing.assert_allclose(actual["ordinary"], np.quantile(expected, [.025, .975]))


def test_culture_resamples_cover_ordered_triples_and_missingness():
    counts = np.array([[[1, 2, 1, 1], [1, 3, 1, 1], [0, 0, 0, 1]],
                       [[1, 1, 0, 1], [1, 2, 0, 1], [1, 1, 1, 1]]])
    scores = culture_resamples(counts, np.array([[.1, .4], [.2, .6]]), ["ours", "other"], 0)
    assert len(scores) == 27 and scores["2/2/2"]["genes"] == 1
    assert scores["0/1/2"]["mae"] == pytest.approx([.175, abs(.4 - .4) / 2 + abs(.6 - .25) / 2])
    assert scores["0/1/2"]["strongest_competitors"] == ["other"]
