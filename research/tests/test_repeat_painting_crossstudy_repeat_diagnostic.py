import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_repeat_diagnostic import paired_summary


def test_large_outlier_does_not_change_ordinary_chemical_summary():
    measured = np.zeros((20, 2))
    one_plate = np.ones_like(measured)
    forecast = np.full_like(measured, 2.0)
    one_plate[-1] = 100
    result = paired_summary(measured, one_plate, forecast, ["a", "b"])
    assert result["mean_paired_gain"] > 0
    assert result["median_paired_gain"] == -1
    assert result["trimmed_mean_paired_gain_10pct"] == -1
    assert result["chemicals_lower_error"] == 1
    assert result["feature_gains"]["a"] == result["feature_gains"]["b"]
