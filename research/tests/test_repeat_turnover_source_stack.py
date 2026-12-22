import numpy as np

from repeat_turnover_source_stack import convex_weights


def test_source_stacking_retains_a_convex_rule_and_does_not_spread_a_family_prior_over_duplicates():
    y = np.linspace(.05, .95, 160)
    inputs = np.column_stack([y, 1-y])
    weights = convex_weights(inputs, y, [.4, .6])
    assert weights[0] > .99 and np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(), 1)
    duplicate = convex_weights(inputs[:, [0, 0, 1]], y, [.2, .2, .6])
    np.testing.assert_allclose(duplicate[0], duplicate[1], atol=1e-8)
    np.testing.assert_allclose(duplicate[0]+duplicate[1], weights[0], atol=1e-5)
