import numpy as np
from repeat_hspc_sister_literature import (
    class_weights,
    conditional_survival,
    rectangles,
)
from scipy.special import ndtr


def test_fate_concordance_preserves_marginals_and_exchangeability():
    p = np.array([0.2, 0.6])
    joint = class_weights(p, 0.7)
    np.testing.assert_allclose(joint.sum(axis=2)[:, 0], p)
    np.testing.assert_allclose(joint, np.swapaxes(joint, 1, 2))
    np.testing.assert_allclose(joint[:, 0, 0], 0.7 * p + 0.3 * p**2)


def test_right_censored_rectangles_include_the_survival_tail():
    median = 15
    bounds = np.array([[8, 10, 12, 14], [10, np.inf, 12, np.inf], [0, 2, 5, np.inf]])
    cdf = lambda x: ndtr(np.log(np.maximum(x, 1e-100) / median) / 0.4)
    expected = (cdf(bounds[:, 1]) - cdf(bounds[:, 0])) * (
        cdf(bounds[:, 3]) - cdf(bounds[:, 2])
    )
    actual = rectangles(bounds, [np.log(median)] * 2, [0.4] * 2, 0)
    np.testing.assert_allclose(actual[:, 1, 0], expected, atol=1e-12)
    np.testing.assert_allclose(actual[:, 0, 1], expected, atol=1e-12)


def test_two_correlated_log_clocks_match_known_gaussian_quadrant():
    # Equal-to-median cutoffs correspond to zero standardized log durations.
    bounds = np.array([[0, 16, 0, 16], [16, np.inf, 16, np.inf]])
    actual = rectangles(bounds, np.log([16, 16]), [0.3, 0.3], 0.65)
    expected = 0.25 + np.arcsin(0.65) / (2 * np.pi)
    np.testing.assert_allclose(actual[:, 0, 1], expected, atol=3e-5)


def test_remaining_life_conditions_on_same_landmark_survival():
    ages = np.array([8.0, 20.0, 30.0])
    mean = np.log(16.0)
    horizons = np.array([2.0, 4.0, 6.0, 12.0])
    joint = class_weights(np.array([0.1, 0.5, 0.9]), 0.9)
    actual = conditional_survival(
        ages, [2.0, 1.0, 0.1667], joint, [mean] * 2, [0.4] * 2, 0
    )
    surv = lambda t: ndtr(-(np.log(t) - mean) / 0.4)
    np.testing.assert_allclose(
        actual, surv(ages[:, None] + horizons) / surv(ages[:, None]), atol=1e-10
    )
