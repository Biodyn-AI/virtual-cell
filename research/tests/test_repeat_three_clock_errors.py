import numpy as np
from repeat_three_clock_errors import events, component


def test_event_baseline_zero_is_excluded_and_threshold_equality_is_counted():
    out = events(
        np.array([0, 8, 8, 10]), np.array([0, 4, 3, 9]), np.array([0, 4, 7, 3]), 0.5
    )
    assert out == {
        "originally_positive": 3,
        "observed": 2,
        "detected": 1,
        "false_alarms": 1,
    }


def test_component_bound_uses_physical_dates_with_equal_weight():
    out = component(
        np.array([0.5, 0.5, 0.5, -0.1]),
        np.array(["date-a", "date-a", "date-a", "date-b"]),
    )
    assert abs(out["gain"] - 0.2) < 1e-12 and out["adjusted_lower"] == -0.1
