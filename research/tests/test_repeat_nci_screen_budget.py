import numpy as np

from scripts.repeat_nci_screen_budget import rank_budget


def test_ties_at_capacity_receive_equal_probability_and_resampling_changes_cutoff():
    labels = np.array([1, 0, 1, 0, 0])
    scores = np.array([.9, .8, .8, .8, .1])
    counts = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 1, 3]])
    recovered, capacity = rank_budget(labels, scores, counts, fraction=.4)
    np.testing.assert_array_equal(capacity, [2, 2])
    np.testing.assert_allclose(recovered, [1 + 1/3, 1])


def test_constant_forecast_expected_yield_equals_random_followup():
    labels = np.array([0, 1, 0, 1, 0, 0])
    counts = np.array([[1, 2, 1, 1, 1, 0], [1, 0, 0, 0, 2, 1]])
    recovered, capacity = rank_budget(labels, np.ones(6), counts, fraction=.5)
    np.testing.assert_allclose(recovered, (counts @ labels) * capacity / counts.sum(1))
