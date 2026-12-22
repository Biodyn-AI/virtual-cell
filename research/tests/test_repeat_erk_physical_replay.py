import numpy as np
import pytest
from repeat_erk_physical_replay import curie_frame, verify_forecast_field


def test_native_pixel_rule_rejects_tied_segmentations_and_repeated_positive_ids():
    # The first track has two admissible centroids; the second has exactly one.
    tracks = [(1, 0, 0), (2, 8, 8), (3, 10, 10), (3, 24, 24), (-1, 32, 32)]
    spots = [
        (0, 0, 3),
        (0, 1, 7),
        (7.4, 7.8, 11),
        (10, 10, 12),
        (24, 24, 13),
        (32, 32, 14),
    ]
    assert curie_frame(tracks, spots) == {2: 11}


def test_complete_baseline_roster_detects_omitted_and_ineligible_tracks():
    clocks = {14: {1: 4, 2: 6}, 16: {1: 8, 2: 7}, 18: {1: 6, 2: np.nan}}
    issued = [
        {
            "minute": 20,
            "track": 1,
            "pre_6": 4.0,
            "pre_4": 8.0,
            "pre_2": 6.0,
            "baseline": 6.0,
        }
    ]
    assert verify_forecast_field([20], clocks, issued, 0)["baseline_values"] == 4
    with pytest.raises(ValueError, match="roster"):
        verify_forecast_field([20], clocks, [], 0)
    issued[0]["baseline"] = 4
    with pytest.raises(ValueError, match="fluorescence"):
        verify_forecast_field([20], clocks, issued, 0)
