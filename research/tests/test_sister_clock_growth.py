from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_change_in_age_mix_and_within_age_rates_add_exactly():
    from sister_clock_growth import decompose

    # The rates within the two strata stay at 0 and 4 divisions per 100 cell-hours.
    first = decompose([100,300], [0,3], [300,100], [0,1])
    assert first["change"] == pytest.approx(-2)
    assert first["age_mix"] == pytest.approx(-2)
    assert first["within_age"] == pytest.approx(0)

    second = decompose([100,300], [0,3], [100,300], [2,6])
    assert second["age_mix"] == pytest.approx(0)
    assert second["within_age"] == pytest.approx(5)


def test_missing_stratum_rate_is_carried_only_for_attribution():
    from sister_clock_growth import decompose

    first = decompose([100,0], [1,0], [100,100], [1,10])
    back = decompose([100,100], [1,10], [100,0], [1,0])
    assert first["age_mix"] == pytest.approx(18)
    assert first["within_age"] == pytest.approx(0)
    assert first["no_earlier_exposure"] == [1]
    assert first["age_mix"] == pytest.approx(-back["age_mix"])
    assert first["common_support"]["change"] == pytest.approx(0)


def test_known_ages_use_left_closed_bins_and_unknown_cells_stay_separate():
    from sister_clock_growth import age_strata

    assert age_strata(np.array([0,1,1,1,1,1,1]),np.array([80,47,48,72,96,143,144])).tolist()==[0,1,2,3,4,4,5]


def test_recording_uses_96_transitions_per_day_and_checks_conservation():
    from sister_clock_growth import daily

    # A single undocumented founder persists through the fourth day, except for
    # one binary division between frames 95 and 96 and an exit on the next step.
    counts = [1]*96+[2]+[1]*288
    events = []
    for frame in range(384):
        events.append([frame,0,0,frame,1 if frame==95 else 0])
        if frame==96:
            events.append([frame,0,1,0,2])
    flow = {"arrivals":[0]*384,"ends":[0]*96+[1]+[0]*287,"division":[0]*95+[1]+[0]*288}
    days = daily(counts,np.asarray(events),flow)
    assert days[0]["divisions"]==1 and days[1]["endings"]==1
    assert days[0]["tracked_cell_hours"]==24
    assert days[1]["tracked_cell_hours"]==24.25
    assert days[0]["rate"]==pytest.approx(100/24)
