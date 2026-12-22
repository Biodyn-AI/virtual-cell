"""Known-answer cases for the marginalization of earlier six-protein models."""
import numpy as np
import pytest
from scripts.repeat_five_margins import (
    GRID, cumulative, literal, marginalize, verify, threshold_indices, conditional_shape,
)


def test_code_direction_and_empty_classes():
    q = np.eye(64)[[0, 1, 21, 32, 63]][None, :, :]
    low, gap = marginalize(q)
    assert gap == 0
    np.testing.assert_array_equal(low[0], [
        [1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1],
        [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 1, 0], [0]*6])


def test_nonuniform_joint_and_numerical_rounding():
    rng = np.random.default_rng(511)
    q = rng.dirichlet(np.ones(64), size=(2, 14))
    low, gap = marginalize(q * (1 + 1e-12))
    assert gap < 1e-12
    np.testing.assert_allclose(low[:, :, 0], q[:, :, 0::2].sum(-1))
    np.testing.assert_allclose(low[:, :, 5], q[:, :, :32].sum(-1))
    for bad in (q[:, :, :63], q / 2, q * np.nan, -q):
        with pytest.raises(ValueError):
            marginalize(bad)


def test_threshold_tie_breaks_down_using_lower_median():
    j = np.flatnonzero(np.diff(GRID[:-1]) == 2)[0]
    x = np.tile([0, GRID[j]+1, 4, 8000, 0, 2], (128, 1))
    x[64:, 4] = 100
    np.testing.assert_array_equal(threshold_indices(x), [0, j, 4, 63, 0, 2])


@pytest.mark.parametrize('j', [0, 8, 63])
def test_reference_masses_and_extreme_anchors(j):
    low = np.array([[0., .1, .6, 1.], [.7, .7, .7, .7]])
    levels = np.linspace(.001, .99999, 64)
    values = cumulative(low, levels, j)
    np.testing.assert_allclose(values, literal(low, levels, j), atol=1e-12)
    np.testing.assert_allclose(values[:, :, j], low, atol=1e-14)
    assert verify(low, levels, j, values) < 1e-10
    recovered = cumulative(np.full_like(low, levels[j]), levels, j)
    np.testing.assert_allclose(recovered, np.broadcast_to(levels, recovered.shape), atol=1e-14)


def test_public_shape_and_measured_empty_bins():
    levels = np.linspace(.00001, .99999, 64)
    ranks = np.array([[.9, .8, .2, .1], [.1, .1, .1, .1]])
    shape = conditional_shape(ranks, levels)
    np.testing.assert_allclose(shape[1], np.tile(levels, (4, 1)), atol=1e-14)
    assert np.min(np.diff(shape, axis=-1)) >= 0
    low = np.array([[.1, .5, .5, .7], [.8, 1., 0., .1]])
    values = cumulative(low, shape, 16)
    assert verify(low, shape, 16, values) < 1e-10
    # The 0.1% empirical component dominates inside a near-empty predicted tail.
    # An equal anchor does not imply the original ordering after conditioning.
    assert shape[0, 1, 2] < shape[0, 2, 2]
    assert values[0, 1, 2] > values[0, 2, 2]
    expected = low[0, 1] * levels[2] / levels[16]
    assert values[0, 1, 2] == pytest.approx(expected, abs=1e-6)
    values[0, 0, 0] = 1.
    with pytest.raises(ValueError):
        verify(low, shape, 16, values)


def test_invalid_shapes_or_anchor_probabilities_are_rejected():
    low = np.array([[0., .3, 1.]])
    levels = np.linspace(.01, .9, 64)
    for x, h, j in ((low, levels, 64), (low, levels, -1), (low-.1, levels, 3),
                    (low, levels[::-1], 0), (low, np.ones(64), 5), (low, levels[1:], 0)):
        with pytest.raises(ValueError):
            cumulative(x, h, j)
