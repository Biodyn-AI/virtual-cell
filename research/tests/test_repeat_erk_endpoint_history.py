import numpy as np
import pandas as pd
import pytest
from repeat_erk_endpoint_history import endpoint_histories


def example():
    return pd.DataFrame(
        {
            "id": ["a0", "b0", "a1", "a2", "a3", "b3", "c3"],
            "field": ["one"] * 6 + ["two"],
            "track": [1, 2, 1, 1, 1, 2, 1],
            "minute": [0, 0, 16, 20, 40, 40, 40],
            "relative_level": [1.0] * 7,
            "baseline": [16.0, 8.0, 32.0, 32.0, 64.0, 8.0, 4.0],
            "response": [1.0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "role": ["calibration", "calibration"] + ["held"] * 5,
        }
    )


def test_endpoint_is_causal_cell_specific_and_order_invariant():
    frame = example()
    rows = endpoint_histories(frame)
    assert rows.index.equals(frame.index)
    assert rows.loc[2, "endpoint_effective_history"] == 0
    weight = 2 ** (-20 / 120)
    assert rows.loc[3, "endpoint_anchor"] == pytest.approx(
        (weight * 2 + 1) / (weight + 1)
    )
    assert rows.loc[4, "past_log_endpoint"] == 3
    assert rows.loc[5, "endpoint_anchor"] == 0
    assert rows.loc[6, "endpoint_effective_history"] == 0
    shuffled = frame.sample(frac=1, random_state=8)
    np.testing.assert_array_equal(rows, endpoint_histories(shuffled).loc[frame.index])


def test_future_is_never_an_input_and_physical_cell_events_are_unique():
    frame = example()
    frame.loc[2, "response"] = 80
    with pytest.raises(ValueError, match="masked"):
        endpoint_histories(frame)
    frame.loc[2, "response"] = np.nan
    frame.loc[4, "minute"] = 20
    with pytest.raises(ValueError, match="duplicate"):
        endpoint_histories(frame)


def test_dose_and_elapsed_time_set_the_weight_and_missing_responses_are_ignored():
    frame = example()
    frame.loc[3, "relative_level"] = 4
    frame.loc[1, "response"] = np.nan
    rows = endpoint_histories(frame)
    assert rows.loc[3, "endpoint_effective_history"] == pytest.approx(
        0.25 * 2 ** (-20 / 120)
    )
    assert rows.loc[5, "endpoint_effective_history"] == 0
