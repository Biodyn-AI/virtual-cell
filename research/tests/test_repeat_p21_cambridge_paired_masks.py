import numpy as np
from repeat_p21_cambridge_paired_masks import pair_objects


def test_reciprocal_pairing_rejects_mergers_and_keeps_stable_tie_order():
    old = np.array([[1,1,1,1,2,2,2,2],[3,3,3,3,0,0,0,0]])
    new = np.array([[1,1,1,1,1,1,1,1],[2,2,3,3,0,0,0,0]])
    match, quality = pair_objects(old, new)
    np.testing.assert_equal(match, [0,1,0,2])
    np.testing.assert_equal(quality, [0,.5,0,.5])


def test_lost_or_small_intersection_cannot_move_a_receiving_nucleus():
    old = np.array([[1,1,1,1,0,2,2]])
    new = np.array([[0,0,0,1,1,0,0]])
    match, quality = pair_objects(old, new)
    np.testing.assert_equal(match,[0,0,0])
    np.testing.assert_equal(quality,[0,0,0])
