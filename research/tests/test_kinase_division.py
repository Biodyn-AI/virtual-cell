from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_held_indices_match_original_sklearn_permutation_order():
    from kinase_division import split_indices
    train, held = split_indices(10)
    assert list(held) == [8, 1]
    assert list(train) == [5, 0, 7, 2, 9, 4, 3, 6]


def test_landmark_excludes_ended_tracks_and_future_samples_cannot_change_input():
    from kinase_division import landmark
    raw = np.ones((3, 2, 80))
    raw[1, 0, 49:] = np.nan
    raw[2, 1, 10] = np.nan
    trace, keep = landmark(raw)
    assert list(keep) == [True, False, True]
    assert trace.shape == (2, 2, 54)
    raw[:, :, 54:] = 99
    assert np.array_equal(trace, landmark(raw)[0])


def test_auc_credits_ties_and_branch_scores_round_trip():
    from kinase_division import auc, fit, infer
    assert auc([0, 0, 1, 1], [0, 1, 1, 2]) == pytest.approx(.875)
    x = np.array([[0, 1], [1, 2], [2, 1], [4, 1], [5, 2], [6, 1]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    for kernel in (False, True):
        weights = fit(x, y, 1., kernel)
        assert auc(y, infer(x, weights)) == 1
        assert np.isfinite(infer([[1, 1]], weights)).all()
