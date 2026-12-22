import numpy as np
from repeat_morphology_mass_source import early_state, landmarks, original_roles


def test_study_date_never_straddles_calibration_and_limits_future_information():
    rows = [
        ("York", "a", "2020-01-01"),
        ("York", "a", "2020-01-02"),
        ("York", "b", "2020-01-02"),
        ("York", "b", "2020-01-03"),
    ]
    assert original_roles(rows) == {
        ("York", "2020-01-01"): "calibration",
        ("York", "2020-01-02"): "calibration",
        ("York", "2020-01-03"): "test",
    }


def test_native_landmarks_use_earlier_tie_distinct_and_bound():
    t = np.array([0, 1 / 3, 2 / 3, 1, 4 / 3, 5 / 3, 2, 8])
    assert landmarks(t, 20, [0, 0.5, 1, 1.5, 2]) == [0, 1, 3, 4, 6]
    assert landmarks(t, 20, [8]) == [7]
    assert (
        landmarks(np.array([0.0, 0.5, 0.9, 1.51, 2.4]), 6, [0, 0.5, 1, 1.5, 2]) is None
    )


def test_physical_eligibility_decided_only_from_five_original_values():
    x = [(10, 4, 1, 2)] * 5
    assert early_state(x) and not early_state([*x[:4], (10, 0, 1, 2)])
    assert not early_state([*x[:4], (10, 1, np.nan, 2)])
