from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cycle_transfer_damage import burden, fit_time, predict_time, rank_cdf


def test_late_foci_do_not_change_a_current_measurement():
    x = np.arange(61, dtype=float)
    first = burden(x, 5, 6)
    x[31:] = 9999
    assert burden(x, 5, 6) == first == (10, 28)


def test_each_daughter_contributes_equal_distributional_weight():
    assert rank_cdf(
        np.array([-2, 2, 2]), np.array([1.0, 0.5, 0.5]), np.array([0.0, 2.0])
    ).tolist() == pytest.approx([0.5, 2.5 / 3])


def test_forecasts_are_monotone_in_horizon_and_fit_skips_held_subjects():
    sample = [
        dict(id=str(i), age=a, level=0.8 + i * 0.04, prior=0.71, elapsed=None, early=2, now=1, end=18 + i)
        for i in range(8)
        for a in (6, 8, 10)
    ]
    fit = fit_time(sample, "age")
    assert fit["calibration_cells"] == 8
    out = predict_time(sample[:2], fit)
    assert np.all(np.diff(out, axis=1) >= 0.0)
