import numpy as np
import pandas as pd

from repeat_erk_pulse_events import event_table, reserve_response


def test_last_measured_calibration_response_is_available_to_later_decisions():
    info = {
        "site": "Curie",
        "acquisition": "example",
        "pulses": [30, 60, 90],
        "levels": [2.0, 2.0, 2.0],
        "events": {"calibration": [30, 60], "held": [90]},
    }
    times = [24, 26, 28, 40, 54, 56, 58, 70, 84, 86, 88]
    source = pd.DataFrame(
        {
            "track": [1] * len(times),
            "minute": times,
            "nucleus": [8.0, 8.0, 8.0, 4.0, 8.0, 8.0, 8.0, 2.0, 8.0, 8.0, 8.0],
        }
    )
    rows = event_table(source, info, "field")
    assert rows.history_count.tolist() == [0, 1, 2]
    assert np.isnan(rows.iloc[0].last_response)
    assert rows.iloc[1].last_response == 1.0
    assert rows.iloc[2].last_response == 2.0
    assert np.isnan(rows.iloc[2].response)
    assert rows.iloc[2].matched_dose_median == 1.5


def test_reserve_recovers_between_known_stimuli():
    by_minute = reserve_response([0, 1, 101], [1.0, 1.0, 1.0], 1.0, 10.0)
    assert by_minute[0] == 0.5
    assert by_minute[1] < 0.3
    assert by_minute[101] > 0.49
