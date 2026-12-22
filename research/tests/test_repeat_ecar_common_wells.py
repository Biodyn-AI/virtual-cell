import numpy as np
import pytest

from scripts.repeat_ecar_common_wells import bound, scenarios


def test_randomization_between_two_opposing_policies():
    payoff = np.array([[3., -1.], [0., 2.]])
    solution = bound(payoff)
    np.testing.assert_allclose(solution['probabilities'], [.5, .5], atol=1e-10)
    np.testing.assert_allclose(solution['dual'], [1/3, 2/3], atol=1e-10)
    assert solution['lower'] == pytest.approx(1.)
    assert solution['upper'] == pytest.approx(1.)


def test_same_query_loss_and_best_policy_reselection_after_omission():
    active = np.array([[1., 8.], [2., 4.], [5., 1.]])
    common = np.array([[3., 6.], [1., 3.], [7., 4.]])
    a, b = scenarios(active, common)
    for i, idx in enumerate(([0,1,2], [1,2], [0,2], [0,1])):
        expected = active[idx].mean(0)
        np.testing.assert_allclose(a[i], common[idx].mean(0)-expected)
        np.testing.assert_allclose(b[i], expected.min()-expected)
    with pytest.raises(ValueError):
        bound(np.full((3, 4), np.nan))
