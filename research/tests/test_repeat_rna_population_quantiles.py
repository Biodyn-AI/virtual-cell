import numpy as np

from repeat_rna_population_quantiles import forecast_distribution, replace_marginal


def test_ties_keep_same_fraction_and_matching_order_recovers_original():
    np.testing.assert_array_equal(replace_marginal([2, 1, 2], [4, 6, 8]), [7, 4, 7])
    p = np.array([.3, .1, .7, .3])
    np.testing.assert_array_equal(replace_marginal(p, p), p)


def test_recent_linear_population_forecast_uses_elapsed_time():
    observed = np.array([[.9, .7, .6], [.6, .3, .2], [.4, .4, .3]])
    ordered = np.sort(observed, axis=0)
    expected = np.sort(np.clip(ordered[:, 2] + .5 * (ordered[:, 2] - ordered[:, 1]), 0, 1))
    np.testing.assert_allclose(forecast_distribution(observed, 2., 4., 5., "linear"), expected)
