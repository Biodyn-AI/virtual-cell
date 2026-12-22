"""Known-answer cases for the direct count controls in study 509."""
import numpy as np
import pytest
from scripts.repeat_five_forest import (
    GRID, leaf_average, leaf_reference, nearest, nearest_reference, panel,
    split_values, partitions, forest_cdf, reference_forest, validate,
)


def counts(column, width=6):
    return np.repeat(np.array(column)[:, None], width, axis=1)


def test_unequal_leaf_sizes_and_overshoot():
    y = counts([0, 0, 1, 200, 4096])
    ref = np.array([3, 5, 3, 3, 5])
    query = np.array([5, 3, 5])
    answer = leaf_reference(y, ref, query)
    np.testing.assert_array_equal(answer[:, 0, 0], [.5, 1/3, .5])
    np.testing.assert_array_equal(answer[:, 0, -1], [.5, 1, .5])
    np.testing.assert_allclose(leaf_average(y, ref, query), answer, atol=1e-14)
    with pytest.raises(ValueError):
        leaf_average(y, ref, np.array([7]))


def test_neighbors_include_the_entire_boundary_group_with_fractional_weights():
    x = counts([1, 3, 3, 3, 1], 5)
    y = counts([0, 0, 2, 4096, 0])
    query = counts([1, 3], 5)
    answers = nearest(x, y, query, (1, 3, 5))
    for k, answer in zip((1, 3, 5), answers, strict=True):
        np.testing.assert_allclose(answer, nearest_reference(x, y, query, k), atol=1e-14)
        np.testing.assert_allclose(answer, nearest(x[::-1], y[::-1], query, (k,))[0], atol=1e-14)
    assert answers[0][1, 0, 0] == pytest.approx(1/3)
    assert answers[1][0, 0, 0] == pytest.approx(7/9)
    assert answers[2][1, 0, -1] == pytest.approx(4/5)


def test_midrank_and_log_stats_use_only_the_personal_reference():
    x = counts([0, 0, 2, 4], 5)
    y = counts([1, 0, 3, 6])
    query = counts([0, 1, 2, 9], 5)
    paired, test = panel(x, y, query, pooled=True)
    assert paired.shape == (4, 22)
    np.testing.assert_array_equal(test[:, 5], [.25, .5, .625, 1.])
    np.testing.assert_allclose(test[0, 10:16], np.log1p(y).mean(0))
    np.testing.assert_allclose(test[2, 16:], np.log1p(y).std(0))
    np.testing.assert_array_equal(paired, panel(x, y, query[:1], pooled=True)[0])
    np.testing.assert_allclose(panel(x, y, query, pooled=False)[1], np.log1p(query))


def test_distributional_split_uses_right_inclusive_thresholds_and_log_widths():
    y = counts([0, 1, GRID[-1]])
    targets = split_values(y, True).reshape(3, 6, -1)
    np.testing.assert_allclose(targets[0, 2]**2, np.diff(np.log1p(GRID)))
    assert targets[1, 1, 0] == 0 and targets[1, 1, 1] > 0
    assert (targets[2] == 0).all()
    np.testing.assert_allclose(split_values(y, False), np.log1p(y))


@pytest.mark.parametrize('pooled', [True, False])
@pytest.mark.parametrize('distribution', [True, False])
def test_literal_forest_and_tie_aware_neighbors(pooled, distribution):
    rng = np.random.default_rng(509)
    x = rng.integers(0, 16, (53, 5))
    y = rng.integers(0, 32, (53, 6))
    query = rng.integers(0, 15, (11, 5))
    train, test = panel(x, y, query, pooled)
    splits = partitions(train, y, test, distribution, trees=5)
    np.testing.assert_array_equal(splits, partitions(train, y, test, distribution, trees=5))
    predicted = forest_cdf(y, splits)
    assert predicted.shape == (11, 6, 64)
    validate(predicted, len(test))
    np.testing.assert_allclose(predicted, reference_forest(y, splits), atol=1e-14)
    for k, estimate in zip((8, 32), nearest(x, y, query, (8, 32)), strict=True):
        np.testing.assert_allclose(estimate, nearest_reference(x, y, query, k), atol=1e-14)


def test_invalid_panels_sizes_and_probabilities():
    x = counts([0, 1, 2], 5)
    y = counts([0, 1, 2])
    for bad in (x - 1, x[:, :4], x + .5, x[:2]):
        with pytest.raises(ValueError):
            panel(bad, y, x, True)
    for k in (0, 4):
        with pytest.raises(ValueError):
            nearest(x, y, x, (k,))
    for bad in (np.nan, 2., .9):
        forecast = np.zeros((3, 6, 64))
        forecast[0, 0, 0] = bad
        with pytest.raises(ValueError):
            validate(forecast, 3)
