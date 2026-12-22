import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from organoid_egf_withdrawal import interpolate


def test_two_donor_calibration_bounds_extrapolation_and_handles_a_tied_feature():
    np.testing.assert_allclose(
        interpolate([0.5, 1.0], [0.2, 0.7], [0, 0.75, 2]), [0.2, 0.45, 0.7]
    )
    np.testing.assert_allclose(interpolate([0, 0], [0.2, 0.7], [0, 1]), [0.45, 0.45])
    np.testing.assert_allclose(
        interpolate([1.0, 0.5], [0.2, 0.7], [0, 0.75, 2]), [0.7, 0.45, 0.2]
    )
