import numpy as np
import pandas as pd
import pytest

from repeat_erk_pulse_source import (
    decision_clocks,
    curie_clock,
    unique_matches,
    phase_minutes,
)
from repeat_erk_pulse_source import curie_rows


def test_curie_source_skips_untracked_minus_one_and_an_unopened_frame(
    tmp_path, monkeypatch
):
    tracks = pd.DataFrame(
        {
            "frame": [0, 1, 1],
            "trackId": [7, 7, -1],
            "Object_Center_0": [1.0, 1.0, 10.0],
            "Object_Center_1": [2.0, 2.0, 10.0],
        }
    )
    nuclei = pd.DataFrame(
        {
            "timestep": [0, 1, 1],
            "Center of the object_0": [1.0, 1.0, 10.0],
            "Center of the object_1": [2.0, 2.0, 10.0],
            "Mean Intensity": ["future-must-stay-unparsed", "4", "5"],
        }
    )
    tracks.to_csv(tmp_path / "Curie_test_NucleiIDs.csv", index=False)
    nuclei.to_csv(tmp_path / "Curie_test_ERKintensities.csv", index=False)
    read = pd.read_csv
    monkeypatch.setattr(
        pd, "read_csv", lambda *a, **kw: read(*a, **{**kw, "chunksize": 1})
    )
    panel, _ = curie_rows(tmp_path, "test", {2})
    assert panel.track.tolist() == [7]
    assert panel.nucleus.tolist() == [4.0]


def test_source_masks_separate_historical_outcomes_and_future_queries():
    pulses = [30, 60, 90, 120, 150]
    clocks = decision_clocks(pulses, 0)
    assert clocks == {"calibration": [30, 60], "held": [90, 120, 150]}
    earlier = phase_minutes(clocks, "early")
    assert {24, 26, 28, 40, 70, 84, 86, 88, 144, 146, 148} <= earlier
    assert earlier.isdisjoint(phase_minutes(clocks, "held"))
    shifted = phase_minutes(clocks, "early", alignment_sensitivity=True)
    assert 90 in shifted
    assert shifted.isdisjoint(phase_minutes(clocks, "held", alignment_sensitivity=True))
    assert curie_clock(50) == 98


def test_new_pulse_during_readout_and_insufficient_recovery_are_ineligible():
    assert decision_clocks([10, 40, 50, 80, 110], 0)["held"] == [80, 110]
    with pytest.raises(ValueError, match="order"):
        decision_clocks([40, 10], 0)
    with pytest.raises(ValueError, match="overlap"):
        phase_minutes({"calibration": [], "held": [30, 46]}, "early")


def test_original_coordinate_rule_rejects_both_kinds_of_ambiguous_match():
    tracks = np.array([[1.0, 1.0], [4.0, 4.0], [4.0, 4.0], [8.0, 8.0], [12.0, 12.0]])
    objects = np.array([[0.9, 0.9], [4.0, 4.0], [8.0, 8.0], [7.0, 8.0], [13.0, 13.0]])
    ti, oi = unique_matches(tracks, objects)
    np.testing.assert_array_equal(ti, [0])
    np.testing.assert_array_equal(oi, [0])


def test_optional_curie_ring_uses_the_same_unique_track_and_admissible_clock(tmp_path):
    tracks = pd.DataFrame(
        {
            "frame": [0, 1],
            "trackId": [3, 3],
            "Object_Center_0": [3, 3],
            "Object_Center_1": [4, 4],
        }
    )
    spots = pd.DataFrame(
        {
            "timestep": [0, 1],
            "Center of the object_0": [3, 3],
            "Center of the object_1": [4, 4],
            "Mean Intensity": [4, "future"],
            "Mean Intensity in neighborhood": [8, "future"],
        }
    )
    tracks.to_csv(tmp_path / "Curie_c_NucleiIDs.csv", index=False)
    spots.to_csv(tmp_path / "Curie_c_ERKintensities.csv", index=False)
    frame, _ = curie_rows(tmp_path, "c", {0}, include_ring=True)
    assert frame[["track", "nucleus", "ring"]].to_dict("records") == [
        {"track": 3, "nucleus": 4.0, "ring": 8.0}
    ]
    prior, _ = curie_rows(tmp_path, "c", {0})
    assert "ring" not in prior
