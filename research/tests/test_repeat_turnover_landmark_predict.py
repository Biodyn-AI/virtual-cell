import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_landmark_predict import assay_inputs, classical_names, feature_sets


def test_identical_landmarks_reconstruct_registered_development_feature_order():
    q = np.array(
        [
            [[0.8, 0.7], [0.6, 0.5]],
            [[0.75, 0.85], [0.46, 0.72]],
            [[0.7, 0.68], [0.35, 0.49]],
        ]
    )
    z = {
        "abundance": np.arange(24.0).reshape(3, 8),
        "slopes": np.array([[0.4, 0.3], [0.2, 0.1], [np.nan, 0.9]]),
        "raw_slopes": np.ones((3, 2)),
        "slope_support": np.ones((3, 2)) * 3,
    }
    f = feature_sets(q, z, np.array([True, True, False]))
    expected = np.column_stack(
        [
            q[:, 0],
            q[:, 1],
            q[:, 0, 1] - q[:, 0, 0],
            q[:, 1, 1] - q[:, 1, 0],
            z["abundance"],
            z["slopes"],
            z["raw_slopes"],
            z["slope_support"],
        ]
    )
    missing = ~np.isfinite(expected)
    expected[2, 14] = 0.3
    np.testing.assert_allclose(f["all"], np.c_[expected, missing])
    assert len(set(classical_names())) == len(classical_names())


def test_calibration_rejects_held_late_fraction_before_fitting():
    ea = {
        "ids": np.array(["A", "B"]),
        "anchor": np.array([True, False]),
        "physical": np.ones((2, 2, 2, 3)) * 0.75,
    }
    late = {
        "ids": ea["ids"],
        "anchor": ea["anchor"],
        "physical": np.ones((2, 2, 3)) * 0.25,
    }
    with pytest.raises(ValueError, match="held"):
        assay_inputs(ea, late)
