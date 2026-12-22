import numpy as np
import pytest

from scripts.repeat_ecar_frontier import solve, scenarios, bounds


def test_nested_weights_and_reselection_on_deletion():
    by = ['x', 'x', 'x', 'y', 'y', 'z']
    groups = ['a', 'a', 'b', 'a', 'a', 'b']
    forecasts = np.array([[1., 5.], [3., 5.], [2., 5.], [4., 1.], [4., 1.], [3., 1.]])
    mass, rivals = scenarios(by, groups, forecasts)
    np.testing.assert_allclose(mass[0], np.array([.25, .25, .5, .5, .5, 1.])/3)
    np.testing.assert_allclose(mass[1], [0., 0., 0., .25, .25, .5])
    np.testing.assert_allclose(rivals, [7/3, 1., 2.5, 3.])
    np.testing.assert_allclose(mass.sum(1), 1.)


def test_minimax_known_answer_and_suboptimal_dual_remains_safe():
    residual = np.array([[1., 4.], [4., 1.]])
    z = np.eye(2)/2.
    estimate = solve(residual, z)
    np.testing.assert_allclose(estimate['weights'], [.5, .5], atol=1e-8)
    np.testing.assert_allclose(estimate['ratio'], [1.25, 1.25], atol=1e-8)
    lower, upper = bounds(residual, z, [1., 0.], [0., 3.], [-13., 99.])
    assert lower <= 1.25 <= upper


def test_cancellation_inside_absolute_value_and_zero_denominator_rejected():
    residual = np.array([[-2., 1.], [2., -1.]])
    answer = solve(residual, np.eye(2))
    assert answer['ratio'][1] < 1e-8
    for bad in (np.zeros((2, 2)), np.array([[1., -1.], [0., 1.]])):
        with pytest.raises(ValueError):
            solve(residual, bad)
    with pytest.raises(ValueError):
        scenarios(['a', 'a'], ['x', 'y'], residual)
