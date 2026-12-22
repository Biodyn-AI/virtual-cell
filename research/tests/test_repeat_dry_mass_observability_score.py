import numpy as np
from repeat_dry_mass_observability_score import calibration_bins, present


def test_strata_use_only_predeclared_calibration_cutoffs():
    np.testing.assert_array_equal(
        calibration_bins(np.array([1.0, 2, 5, 6]), [2, 4, 5]), [0, 1, 3, 3]
    )
    np.testing.assert_array_equal(
        present(np.array([3, np.nan, 0, -1, np.inf])), [1, 0, 0, 0, 0]
    )
