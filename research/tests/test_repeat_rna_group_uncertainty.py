import numpy as np
import pytest

from repeat_rna_group_uncertainty import group_statistics, updated_anchor
from repeat_rna_joint_rate import joint_anchor


def test_stratum_order_and_empty_groups_leave_uncertainty_unchanged():
    labeled = np.array([[10, 20, 0], [3, 0, 0], [0, 0, 0]])
    unlabeled = np.array([[20, 40, 0], [2, 0, 0], [0, 0, 0]])
    ratios, effective, _ = group_statistics(labeled, unlabeled)
    np.testing.assert_array_equal(ratios, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(effective, [1.8, 1, 0])
    reordered = group_statistics(labeled[:, ::-1], unlabeled[:, ::-1])
    np.testing.assert_allclose(reordered[:2], (ratios, effective))


def test_real_between_plate_variation_inflates_uncertainty_even_at_equal_pooled_fraction():
    l = np.array([[50, 50], [10, 90], [0, 1000]])
    u = np.array([[50, 50], [90, 10], [1000, 0]])
    ratios, _, _ = group_statistics(l, u)
    assert ratios[0] == 1
    assert 1 < ratios[1] < ratios[2] == 16


def test_every_original_anchor_reproduces_without_inflation():
    c = np.array([[2, 7, 1, 3, 1, 5, 2, 4], [800, 100, 4, 20, 500, 300, 20, 100]])
    external = np.array([-.7, .3])
    original = joint_anchor(c, external, .2, .12, .5, True)
    np.testing.assert_array_equal(updated_anchor(c, external, .2, np.ones((2, 2))), original)
    assert not np.array_equal(updated_anchor(c, external, .2, np.full((2, 2), 8)), original)


def test_rejects_nonphysical_counts():
    with pytest.raises(ValueError):
        group_statistics(np.array([[2.5, 3]]), np.array([[0, 1]]))
