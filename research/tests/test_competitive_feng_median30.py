from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_robust_reference_changes_intercept_and_preserves_target_differences():
    from competitive_feng_median30 import median_reference

    prior = np.array([[2.0, -1.0], [5.0, 9.0]])
    shifted = median_reference(prior, np.array([4.0, 8.0]), np.array([1.0, 6.0]))
    np.testing.assert_array_equal(shifted, [[-1.0, -3.0], [2.0, 7.0]])
    np.testing.assert_array_equal(shifted[1] - shifted[0], prior[1] - prior[0])


def test_final_roster_excludes_nonunique_donors_and_all_reserved_targets():
    from competitive_feng_median30 import remaining

    assert remaining(['X', 'X', 'D', 'A', 'B', 'C'], ['X', 'D', 'A', 'B'], {'D'}) == ['A', 'B']


def test_portable_ensemble_reuses_pilot_coordinates_and_projects_new_donors():
    from competitive_feng_median30 import apply_fit

    fit = dict(
        donor_axis=np.array(['A', 'B']),
        panel_indices=np.array([1]),
        source_center=np.array([2.0]),
        receiving_center=np.array([5.0]),
        receiving_median=np.array([4.0]),
        slope=np.array([2.0]),
        projection=np.array([[1.0, 0.0]]),
        projected_mean=np.array([1.0]),
        pilot_targets=np.array(['old']),
        pilot_embedding=np.array([[6.0]]),
        liu_weights=np.array([[3.0]]),
        liu_intercept=np.array([5.0]),
    )
    # New donor maps to PC=2, while the earlier donor retains its fitted pilot coordinate of 6.
    forecasts = apply_fit(fit, ['new', 'old'], np.array([[3.0, 3.0], [3.0, 3.0]]))
    np.testing.assert_array_equal(forecasts, [[8.0], [14.0]])
