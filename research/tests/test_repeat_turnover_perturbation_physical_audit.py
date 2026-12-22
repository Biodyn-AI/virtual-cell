import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_physical_audit import arm_rows, physical_effects


def test_matched_donor_effect_requires_the_same_donor_and_allows_named_reordering():
    one = {
        "ids": np.array(["A", "B", "C"]),
        "physical": np.array(["x", "y", "z"]),
        "anchor": np.array([True, True, False]),
        "late_cal": np.array([[0.1, 0.6, 0.7], [0.2, np.nan, np.nan], [np.nan] * 3]),
    }
    two = {
        "ids": np.array(["B", "A", "C"]),
        "physical": np.array(["z", "x", "y"]),
        "anchor": np.array([True, True, False]),
        "late_cal": np.array([[np.nan, np.nan, 0.4], [0.9, 0.5, 0.65], [np.nan] * 3]),
    }
    genes, x, y = arm_rows(one, two, "late_cal", True)
    med, paired, count, _ = physical_effects(x, y, True)
    assert genes == ["A", "B"]
    assert med == pytest.approx([0.05, 0.2])
    assert paired[0] == pytest.approx(0.2)
    assert np.isnan(paired[1]) and count == [3, 0]
    _, unrelated, _, _ = physical_effects(x, y, False)
    assert unrelated is None


def test_calibration_reviewer_rejects_unmasked_query_and_repeated_donor_id():
    arm = {
        "ids": np.array(["A", "B"]),
        "physical": np.array(["x", "y"]),
        "anchor": np.array([True, False]),
        "late_cal": np.array([[0.5, 0.6], [0.7, np.nan]]),
    }
    with pytest.raises(ValueError, match="forbidden"):
        arm_rows(arm, arm, "late_cal", True)
    arm["late_cal"][1, 0] = np.nan
    arm["physical"] = np.array(["x", "x"])
    with pytest.raises(ValueError, match="duplicate"):
        arm_rows(arm, arm, "late_cal", True)
