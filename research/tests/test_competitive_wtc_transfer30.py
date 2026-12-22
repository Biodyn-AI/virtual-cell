from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_reproducible_center_erases_opposite_shifts_and_preserves_small_shared_signal():
    from competitive_wtc_transfer30 import shared_profiles

    a = np.array([[2.0, -3.0, 1.0], [6.0, -1.0, -1.0]])
    b = np.array([[3.0, 1.0, 2.0], [1.0, 3.0, 3.0]])
    centers = shared_profiles(np.array([a, b]))
    np.testing.assert_allclose(centers['stable'], [2.0, 0.0, 0.0])
    np.testing.assert_allclose(centers['mean'], (a + b).mean(0) / 2)


def test_donor_kernel_centers_only_on_training_and_ignores_absent_features():
    from competitive_wtc_transfer30 import donor_residuals

    train = np.array([[1.0, 5.0, np.nan], [-1.0, 5.0, np.nan]])
    query = np.array([[1.0, 5.0, 80.0], [-1.0, np.nan, 1.0], [np.nan, 5.0, 0.0]])
    y = np.array([[2.0, -2.0], [-2.0, 2.0]])
    predictions = donor_residuals(train, query, y)
    expected = np.vstack([4 * y[0] / (4 + 2 * 1), 4 * y[1] / (4 + 2 * 1), [0.0, 0.0]])
    np.testing.assert_allclose(predictions['ridge_1'], expected, atol=1e-12)
    # Predictions for one query cannot depend on other candidates in the evaluation batch.
    np.testing.assert_allclose(donor_residuals(train, query[:1], y)['ridge_1'], expected[:1])


def test_folds_are_symbol_based_disjoint_and_cover_the_roster():
    from competitive_wtc_transfer30 import folds

    names = ['C', 'Q', 'B', 'L', 'J', 'P', 'F', 'G', 'H', 'X', 'M']
    partition = folds(names, 5)
    assert max(map(len, partition)) - min(map(len, partition)) == 1
    assert set.union(*(set(x) for x in partition)) == set(names)
    assert partition == folds(list(reversed(names)), 5)
