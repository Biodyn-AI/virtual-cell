import numpy as np
from scipy.stats import betabinom

from repeat_hela_culture_counts import culture_count_probability, measurable_count_weights


def test_correlated_counts_match_beta_binomial_and_single_culture():
    p = np.array([0.03, 0.4, 0.82, 0.999])
    total = np.array([1, 2, 3, 3])
    zero = np.array([1, 0, 1, 3])
    concentration = 2.7
    expected = betabinom.pmf(zero, total, p * concentration, (1 - p) * concentration)
    np.testing.assert_allclose(culture_count_probability(p, total, zero, concentration), expected)
    np.testing.assert_allclose(culture_count_probability(p, 1, 1, concentration), p)
    np.testing.assert_allclose(culture_count_probability(p, 3, 3, np.inf), p**3)


def test_future_measurability_uses_early_depth_alone_and_conditions_on_some_coverage():
    train_depth = np.array([0, 1, 2, 3, 4], float)
    covered = np.array([1, 1, 1, 2, 3])
    weights = measurable_count_weights(train_depth, covered, [0, 4], 3, neighbors=2)
    np.testing.assert_allclose(weights, [[1, 0, 0], [0, 0.5, 0.5]])
    np.testing.assert_allclose(measurable_count_weights(train_depth, np.ones(5, int), [7], 1), [[1]])
