import numpy as np
import pandas as pd
import pytest
from repeat_penn_erk_source import field_design, native_rows


def test_native_seconds_and_control_schedule_are_aligned_without_rounding():
    control = {
        "date": "2024-07-30",
        "cell_line": "STE1",
        "level": 0.1,
        "pulse_seconds": [1200, 3600, 5400, 7200, 9000],
        "seconds_per_frame": 60,
    }
    info = field_design(control, 0)
    assert info["site"] == "Penn" and info["pulses"] == [20, 60, 90, 120, 150]
    assert info["events"]["held"] == [90, 120, 150]
    control["pulse_seconds"] = [1201, 3600]
    with pytest.raises(ValueError, match="clock"):
        field_design(control, 0)


def test_native_source_only_converts_registered_fluorescence_and_counts_ambiguity(
    tmp_path,
):
    path = tmp_path / "raw.csv.gz"
    pd.DataFrame(
        {
            "track_id": ["0", "1", "1", "2", "3", "-1"],
            "time_in_seconds": [840, 840, 840, 840, 1200, 840],
            "nuc_ERKKTR_intensity_mean": ["7", "4", "5", "", "unopened future", "8"],
        }
    ).to_csv(path, index=False)
    frame, first, audit = native_rows(path, {14})
    assert first == 14 and frame.track.tolist() == [0, 2]
    assert frame.nucleus.iloc[0] == 7 and np.isnan(frame.nucleus.iloc[1])
    assert audit["ambiguous_rows"] == 2 and audit["untracked_rows"] == 1
