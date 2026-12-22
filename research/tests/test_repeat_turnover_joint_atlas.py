import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_joint_atlas import conditional, correlation, normal_score


def test_conditional_missingness_and_measurement_noise_match_direct_covariance_solve():
    c = np.array([[1.0, 0.4, 0.6], [0.4, 1.0, 0.2], [0.6, 0.2, 1.0]])
    x = np.array([[0.2, np.nan], [0.4, -0.1], [np.nan, np.nan]])
    noise = np.array([0.5, 0.9, 1.0])
    y = conditional(c, x, noise)
    assert np.isclose(y[0], 0.6 * 0.2 / 1.5)
    assert np.isclose(
        y[1], c[2, :2] @ np.linalg.solve(c[:2, :2] + np.diag([0.9, 0]), x[1])
    )
    assert y[2] == 0


def test_constant_calibration_and_unmeasured_lab_do_not_create_spurious_correlations():
    assert np.array_equal(
        normal_score([0.5, 0.5, 0.5], np.array([0.5, 0.5])), [0.0, 0.0]
    )
    c = correlation(
        np.array(
            [
                [0.1, 0.1, np.nan],
                [0.2, 0.3, np.nan],
                [0.9, 0.8, np.nan],
                [1.0, 0.9, np.nan],
            ]
        )
    )
    assert np.allclose(np.diag(c), 1.0) and c[2, 0] == 0 and c[2, 1] == 0


def test_receiving_labels_and_other_states_from_the_same_lab_are_excluded():
    from repeat_turnover_joint_atlas import forecast, histories
    from test_repeat_turnover_reliability import toy

    a, b, c = toy(), toy(), toy("other")
    inputs = {"original": a, "same_lab": b, "outside": c}
    x, cov = histories("original", inputs)
    first = forecast(a, x, cov)
    a["late"][~a["anchor"]] = 0.123
    b["late"][:] = 0.91
    after, next_cov = histories("original", inputs)
    np.testing.assert_array_equal(x, after)
    np.testing.assert_array_equal(cov, next_cov)
    second = forecast(a, after, next_cov)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
