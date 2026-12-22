import numpy as np
import pandas as pd
from repeat_erk_background_transfer import donor_template, optical_response


def test_background_attenuates_signal_on_the_raw_camera_scale():
    r = np.array([1.0, 1.0, 1.0, -1.0])
    f = np.array([0.0, 0.5, 1.0, 0.5])
    np.testing.assert_allclose(
        optical_response(r, f), [0.0, np.log2(4 / 3), 1.0, np.log2(2 / 3)]
    )


def test_dose_templates_exclude_all_fields_at_the_omitted_time_and_weight_pulses_equally():
    rows = pd.DataFrame(
        {
            "field": ["a", "a", "a", "b", "a", "b", "a"],
            "pulse": [1, 1, 1, 1, 2, 2, 3],
            "dose": [10] * 7,
            "raw": [1.0, 1.0, 1.0, 3.0, 5.0, 7.0, 1000.0],
            "corrected": [2.0, 2.0, 2.0, 6.0, 10.0, 14.0, 1500.0],
        }
    )
    raw, corrected = donor_template(rows, np.array([10]), omit=3)
    np.testing.assert_array_equal(raw, [4.0])
    np.testing.assert_array_equal(corrected, [8.0])


def test_unshared_dose_interpolates_in_log_dose_and_clamps_outside_support():
    rows = pd.DataFrame(
        {
            "field": ["a", "a"],
            "pulse": [1, 2],
            "dose": [100.0, 400.0],
            "raw": [0.0, 1.0],
            "corrected": [2.0, 4.0],
        }
    )
    raw, corrected = donor_template(rows, np.array([50.0, 200.0, 400.0, 800.0]))
    np.testing.assert_allclose(raw, [0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(corrected, [2.0, 3.0, 4.0, 4.0])
