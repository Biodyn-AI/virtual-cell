import numpy as np
import pytest

from repeat_hela_parent_transfer import parent_transfer, stacking_weights


def test_parent_deviations_transfer_with_measured_precision_and_available_parent():
    altered = np.array([.15, .12, .95])
    wild = np.array([.1, .2, .2])
    forecast = parent_transfer(altered, wild, [.14, np.nan, .8], [200, 0, 100000],
                               [.4, .4, .4], [.2, .2, .2], 0.)
    np.testing.assert_allclose(forecast, [.19, .12, 1.])
    unchanged = parent_transfer(altered, wild, [.14, np.nan, .8], [200, 0, 100000],
                                [.4]*3, [.2]*3, 0., amplitude=False)
    assert unchanged[0] == pytest.approx(.17)


def test_convex_weights_match_dense_one_dimensional_search():
    models = np.array([[.0, .6], [.3, .7], [.2, .5], [.25, .6]])
    target = np.array([.1,.42,.49,.28])
    weights = stacking_weights(models, target)
    grid = np.linspace(0, 1, 2001)
    forecasts = models[:, [0]] * grid + models[:, [1]] * (1-grid)
    best_member = abs(models-target[:,None]).mean(0).min()
    objective = abs(forecasts-target[:,None]).mean(0)/best_member + .04*(grid-.5)**2
    assert weights.sum() == pytest.approx(1)
    assert abs(weights[0] - grid[objective.argmin()]) <= .001
    np.testing.assert_allclose(stacking_weights(np.ones((4,3)),np.ones(4)),np.ones(3)/3)
    with pytest.raises(ValueError):
        stacking_weights(models, [np.nan] * len(target))
