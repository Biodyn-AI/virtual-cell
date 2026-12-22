from itertools import combinations, product
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from review_chodosh_disjoint_cultures import complementary_gain


class CultureSplitsTest(unittest.TestCase):
    def test_matches_naive_physical_partition(self):
        # Two dose groups share one control group. Every chosen half has one disjoint complement.
        physical = np.array([[[1., 2.], [2., 2.], [4., 1.], [7., 3.]],
                             [[2., 1.], [4., 3.], [4., 4.], [5., 5.]],
                             [[4., 3.], [6., 4.], [7., 5.], [9., 8.]]])
        forecasts = np.array([[1., -.3], [2., 1.]])
        gains, partners = complementary_gain(physical, forecasts)
        pairs = list(combinations(range(4), 2))
        naive = []
        for assignment in product(range(len(pairs)), repeat=3):
            means = np.array([group[list(pairs[p])].mean(axis=0) for group,p in zip(physical,assignment)])
            changes = means[1:] - means[0]
            naive.append((abs(changes) - abs(changes - forecasts)).mean(axis=0))
        np.testing.assert_allclose(gains, naive)
        np.testing.assert_array_equal(partners[partners], np.arange(216))
        self.assertFalse(np.any(partners == np.arange(216)))
        for idx in (3, 29, 200):
            selected = np.unravel_index(idx, (6, 6, 6))
            opposite = np.unravel_index(partners[idx], (6, 6, 6))
            self.assertTrue(all(set(pairs[a]).isdisjoint(pairs[b]) for a,b in zip(selected,opposite)))

    def test_rejects_missing_group_or_replicate(self):
        with self.assertRaises(ValueError):
            complementary_gain(np.ones((2, 3, 1)), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            complementary_gain(np.ones((2, 4, 1)), np.ones((2, 1)))
