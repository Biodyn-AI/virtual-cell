import numpy as np
import pytest

from scripts.repeat_nci_surface_shape import coordinates, decreasing, permute


def test_projection_pools_only_violating_blocks():
    curves = [[1, 2, 0], [3, 0, 2], [-3, 0, 1], [4, 0, -4], [2, 2, 2]]
    expected = [[1.5, 1.5, 0], [3, 1, 1], [-2/3]*3, [4, 0, -4], [2]*3]
    np.testing.assert_allclose(decreasing(np.array(curves)), expected)


def test_matching_uses_row_major_indices_and_skips_center():
    curves = np.array([[[90, 60, 30], [80, 84, 40]]])
    levels, shape = coordinates(curves)
    assert levels.shape == (1, 8, 4) and shape.shape == (1, 8, 10)
    np.testing.assert_array_equal(levels[0, 0], [80, 90, 72, 70])
    np.testing.assert_array_equal(shape[0, 0], [-4, 44, -48, 4, -2, 30, 30, 0, 0, 0])
    np.testing.assert_array_equal(shape[0, 1, :5], [-4, 44, -48, 4, 2])
    np.testing.assert_array_equal(levels[0, :, 0], [80, 84, 40, 60, 40, 30, 30, 30])


def test_swap_with_tied_readings_and_negative_growth():
    curves = np.array([[[20, 10, -5], [20, 15, -5]], [[5, 5, 10], [5, 5, 10]]])
    for forward, reverse in zip(coordinates(curves), coordinates(curves[:, ::-1]), strict=True):
        np.testing.assert_array_equal(forward, reverse[:, [0, 3, 5, 1, 6, 2, 4, 7]])


def test_shuffle_stays_inside_drug_pairs_and_retains_whole_grids():
    features = np.arange(8*8*10).reshape(8, 8, 10)
    pairs = np.array(['b', 'a', 'b', 'b', 'a', 'a', 'a', 'b'])
    shuffled = permute(features, pairs)
    np.testing.assert_array_equal(shuffled, permute(features, pairs))
    assert not np.array_equal(shuffled, features)
    for k in set(pairs):
        restored = sorted(shuffled[pairs == k].tolist())
        assert restored == features[pairs == k].tolist()


def test_reject_incomplete_or_extra_channels():
    for curves in [np.ones((4, 3, 3)), np.empty((0, 2, 3)), np.full((1, 2, 3), np.nan)]:
        with pytest.raises(ValueError):
            coordinates(curves)
    with pytest.raises(ValueError):
        permute(np.ones((2, 8, 10)), np.array(['a']))
