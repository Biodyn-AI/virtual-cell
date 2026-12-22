import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_group_assignment_is_disjoint_and_unknown_acquisitions_fail():
    from division_intervals import donor_role

    assert donor_role("train/labels/0403.420.npy") == "audit"
    assert donor_role("train/labels/0607.7.npy") == "calibration"
    assert donor_role("train/labels/0610.7.npy") == "fit"
    with pytest.raises(ValueError):
        donor_role("train/labels/9801.7.npy")


def test_calibration_uses_finite_sample_upper_order_statistic_and_interval_score():
    from division_intervals import calibration_delta, interval_metrics

    lo, hi = np.zeros(10), np.zeros(10)
    y = np.arange(1, 11)
    assert calibration_delta(y, lo, hi, 0.1) == 10
    m = interval_metrics(
        np.array([1.0, 5.0]), np.array([1.0, 3.0]), np.array([2.0, 3.0]), np.array([1.5, 3.0]), 0.1
    )
    assert m["coverage"] == 0.5 and m["upper_misses"] == 1
    assert m["mean_score_h"] == 20.5


def test_synthetic_slowdown_uses_only_matched_donor_prefix_and_keeps_endpoint_units():
    from division_intervals import warped

    x = np.vstack([np.arange(201), np.arange(201)[::-1]])
    a = warped(x, 8, 2.0)
    x[:, 49:] = 1000
    b = warped(x, 8, 2.0)
    np.testing.assert_allclose(a, b)
    assert a.shape == (22,)


def test_weighted_quantiles_are_ordered_and_respect_a_dominant_donor():
    from division_intervals import weighted_quantiles

    q = weighted_quantiles(np.array([[4, 1, 2]]), np.array([[0.01, 0.98, 0.01]]), [0.05, 0.5, 0.95])
    np.testing.assert_array_equal(q, [[1, 1, 1]])


def test_live_intervals_accept_a_prefix_ending_exactly_at_the_landmark_and_use_the_donor_corrections():
    from division_intervals_predict import apply_corrections

    values = {"nearest": np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])}
    calibration = {
        "nearest/0.1": {"pooled": 1.0, "group": {"first": 0.5, "second": 2.0}},
        "nearest/0.2": {"pooled": 0.5, "group": {"first": 1.0, "second": 0.5}},
    }
    got = apply_corrections(values, calibration)
    assert got["nearest.pooled.90"] == [0.0, 3.0, 6.0]
    assert got["nearest.worst_prefix.80"] == [1.0, 3.0, 5.0]
