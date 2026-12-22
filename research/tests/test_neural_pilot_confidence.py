from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from neural_pilot_confidence import pilot_scores, compare_halves

def test_pilot_margin_is_symmetric_and_shared_signals_do_not_identify_a_target():
    profiles = np.stack((np.eye(4), np.eye(4)))
    score = pilot_scores(profiles)
    assert np.allclose(score['margin'], 4 / 3)
    identical = np.tile([0., 1., 0., 2.], (2, 4, 1))
    assert np.allclose(pilot_scores(identical)['margin'], 0)
    profiles[1, 0] = profiles[1, 2]
    assert np.allclose(pilot_scores(profiles)['margin'], pilot_scores(profiles[::-1])['margin'])

def test_exact_permutation_preserves_coverage_and_counts_observed_set():
    scores = compare_halves(np.array([1., 2., 3., 4.]), [False, False, True, True])
    assert scores['selected'] == 3.5
    assert scores['unselected'] == 1.5
    assert scores['one_sided_p'] == pytest.approx(1 / 6)

def test_sampled_large_panel_null_is_bounded_and_reproducible():
    from neural_pilot_confidence import null_allocations
    first, exact = null_allocations(38)
    second, _ = null_allocations(38)
    assert not exact and first.shape == (50000, 19)
    assert np.array_equal(first, second)
    assert np.all(np.diff(np.sort(first, axis=1), axis=1) > 0)
