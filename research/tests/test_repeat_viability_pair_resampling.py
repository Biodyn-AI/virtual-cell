import numpy as np
import pytest

from scripts.repeat_viability_pair_resampling import draw


def test_keep_all_grids_under_each_new_pair_key():
    pairs = np.array(['b', 'c', 'a', 'c', 'b', 'z', 'z', 'y'])
    screens = np.array([0]*5+[1]*3)
    rng = np.random.default_rng(16)
    repeated = False
    for _ in range(10):
        ids, keys = draw(pairs, screens, rng)
        np.testing.assert_array_equal(np.unique(keys), np.arange(5))
        old = []
        for k in range(5):
            members = ids[keys == k]
            original = pairs[members[0]]
            assert np.all(screens[members] == int(k >= 3))
            np.testing.assert_array_equal(members, np.flatnonzero(pairs == original))
            old.append(original)
        repeated |= len(set(old)) < 5
    assert repeated


def test_random_stream_is_reproducible():
    args = (np.array(['a', 'b', 'a', 'c', 'd']), np.array([1, 0, 1, 0, 0]))
    first, second = [draw(*args, np.random.default_rng(316)) for _ in range(2)]
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)
    with pytest.raises(ValueError):
        draw(args[0], args[1][:-1], np.random.default_rng(316))
