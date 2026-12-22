import numpy as np

from repeat_turnover_conditional_weights import conditional_blend, measurement_features


def test_support_features_are_invariant_to_physical_sample_order():
    early = np.array([[.2, np.nan, .8], [.5, .5, .5]])
    predictors = np.array([[.3, .4, .45], [.7, .8, .2]])
    x = measurement_features(early, predictors)
    np.testing.assert_allclose(x, measurement_features(early[:, ::-1], predictors))
    np.testing.assert_allclose(x[0], [.5, 2/3, .3, .05])


def test_local_blending_learns_opposite_reliability_without_receiver_labels():
    low = np.arange(400) < 200
    oof = np.column_stack([~low, low, np.full(400, .5)]).astype(float)
    x = np.tile(np.array([.1, 1, 0, .5]), (400, 1)); x[~low, 0] = .9
    ix = [0, -1]
    predictions, weights = conditional_blend(x, np.zeros(400), oof, x[ix], oof[ix])
    assert max(predictions) < .15
    assert weights[0, 0] > .8 and weights[1, 1] > .8
    np.testing.assert_allclose(weights.sum(1), 1.)
    # The matched ablation removes only the first predictive column.
    no_kinetic, _ = conditional_blend(x, np.zeros(400), oof[:, 1:], x[ix], oof[ix, 1:])
    assert no_kinetic[0] >= .5 and no_kinetic[1] < .15
