import pytest
from repeat_dry_mass_source_audit import verify_york_clock
from repeat_dry_mass_utah_remote import time_signature


def test_identical_elapsed_traces_can_have_different_decision_times():
    a = time_signature(3, 10, 4, 10, 1.0, 3.0)
    b = time_signature(3, 10, 40, 46, 13.0, 15.0)
    assert a != b


def test_york_requires_original_fifth_observation_and_field_time():
    sidecar = {
        "first_frame": "31",
        "final_early_frame": "51",
        "first_hours": "3.0",
        "final_early_hours": "5.0",
    }
    assert verify_york_clock(sidecar, 31, 51) is None
    with pytest.raises(ValueError):
        verify_york_clock(sidecar, 30, 50)
    with pytest.raises(ValueError):
        verify_york_clock(sidecar, 31, 52)


def test_strictly_future_pairs_exclude_simultaneous_measurements():
    from repeat_dry_mass_clocks import summarize_times

    fields = {"a": [2, 2, 4], "b": [6]}
    report = summarize_times(fields)
    assert report["pairs_with_strictly_future_peer"] == 2
    assert report["ordered_distinct_within_field_pairs"] == 6
    assert report["future_peer_fraction"] == pytest.approx(1 / 3)
