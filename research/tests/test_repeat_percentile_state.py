"""Test the paired class convention, dependence correction and normalization."""
import numpy as np
import pytest

from scripts.repeat_percentile_state import correct, independence, normalize, paired, odds


def test_component_pairs_allow_exclusion_at_the_same_margins():
    weights = np.zeros((2, 4, 4))
    weights[0, 0, 1] = weights[0, 1, 0] = .5
    weights[1, 1, 0] = 1.
    high = np.zeros((2, 2, 4))
    high[:, :, 1] = 1.
    actual = paired(weights, high)
    np.testing.assert_array_equal(actual, [[0., .5, .5, 0.], [0., 1., 0., 0.]])
    np.testing.assert_array_equal(independence(actual)[0], np.full(4, .25))


def test_odds_reconstruct_the_table_and_preserve_both_margins():
    rng = np.random.default_rng(42)
    original = rng.dirichlet(np.ones(4), 35)
    ratio = original[:, 0]*original[:, 3]/(original[:, 1]*original[:, 2])
    np.testing.assert_allclose(correct(independence(original), ratio), original, atol=1e-13)
    deterministic = np.eye(4)
    np.testing.assert_array_equal(correct(deterministic, np.array([3., 1., .01, 1.])), deterministic)
    np.testing.assert_allclose(correct(original, np.ones(len(original))), independence(original), atol=1e-13)
    with pytest.raises(ValueError):
        correct(original, np.zeros(len(original)))


def test_pooled_group_counts_and_smoothing():
    ratio = odds(np.array([0, 0, 1, 1, 1]), np.array([0, 3, 1, 2, 2]))
    np.testing.assert_allclose(ratio, [25./16., 16./30.])
    q = normalize(np.array([[0., 0., 2., 0.]]))
    assert q.min() == 2.5e-7
    np.testing.assert_allclose(q.sum(1), 1.)
    with pytest.raises(ValueError):
        normalize(np.zeros((3, 4)))
