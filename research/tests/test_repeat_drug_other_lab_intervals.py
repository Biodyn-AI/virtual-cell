import numpy as np

from repeat_drug_other_lab_intervals import source_offsets


def test_source_offsets_use_own_quantile_and_reduce_weight_for_far_doses():
    measured = np.array([0., .5, 1.])
    prediction = np.zeros((3, 2, 5))
    prediction[:, 1, :] = .1
    dose = np.array([1., 1., 16.])
    offsets, effective = source_offsets(measured, prediction, dose, 1.)
    weights = np.array([1., 1., 1 / 16])
    np.testing.assert_allclose(effective, weights.sum() ** 2 / (weights @ weights))
    np.testing.assert_allclose(offsets[0], [0., 0., .5, .5, .5])
    np.testing.assert_allclose(offsets[1], offsets[0] - .1)


def test_equal_doses_select_lower_median_even_when_each_weight_is_inexact():
    measured = np.arange(12, dtype=float)
    forecast = np.zeros((12, 1, 5))
    offsets, _ = source_offsets(measured, forecast, np.full(12, .316311), .13)
    np.testing.assert_array_equal(offsets[0], [0, 2, 5, 8, 11])
