import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_whole_dates_assign_first_ceiling_fifth_to_calibration():
    from repeat_fibroblast_respiration_data import date_roles

    dates = [
        "20170101",
        "20170101",
        "20170102",
        "20170103",
        "20170104",
        "20170105",
        "20170106",
    ]
    roles = date_roles(dates)
    assert {k for k, v in roles.items() if v == "calibration"} == {
        "20170101",
        "20170102",
    }


def test_munich_projection_never_parses_a_held_inhibitor_or_post_assay_cell_count():
    from repeat_fibroblast_respiration_data import munich_read
    from io import StringIO

    header = (
        "plate_id\tCell_line\tcell_culture\twell\ttime\tInterval\tOCR\tcell_n\tTreat\n"
    )
    body = "".join(
        f"2017010{date}_1000\t{donor}\t{donor}_{date}\tA02\t{cycle}\t{interval}\t{level}\tUNAVAILABLE\t{treat}\n"
        for date in (1, 2)
        for donor in ["a"]
        for cycle, interval, level, treat in [
            (1, "Int1", 10, "Initial"),
            (2, "Int1", 13, "Initial"),
            (3, "Int1", 12, "Initial"),
            (4, "Int2", 3 if date == 1 else "SEALED", "OLIGOMYCIN"),
            (5, "Int2", 4 if date == 1 else "SEALED", "OLIGOMYCIN"),
            (6, "Int2", 5 if date == 1 else "SEALED", "OLIGOMYCIN"),
            (7, "Int3", "ALWAYS SEALED", "FCCP"),
        ]
    )
    early, cal = munich_read(
        StringIO(header + body),
        {"20170101": "calibration", "20170102": "held"},
        "early",
    )
    assert len(early) == 2 and len(cal) == 1 and cal[0]["response"] == 4.0
    assert "cell_n" not in early[0] and early[1]["basal2"] == 12
    with pytest.raises(ValueError):
        munich_read(
            StringIO(header + body),
            {"20170101": "calibration", "20170102": "held"},
            "held",
        )


def test_response_window_requires_all_registered_cycles_in_the_primary():
    from repeat_fibroblast_respiration_data import response_rows

    a = response_rows(
        {"W": {4: 1.0, 6: 4.0}, "Q": {4: 2.0, 5: -1.0, 6: 9.0}}, ["W", "Q"], (4, 5, 6)
    )
    assert np.isnan(a[0]["response"]) and a[0]["measured_cycles"] == 2
    assert a[1]["response"] == 2.0 and a[1]["measured_cycles"] == 3


def test_columbia_keeps_explicit_donor_ids_and_uses_plate_identity_only_for_single_donor():
    from repeat_fibroblast_respiration_columbia import donor_name

    assert donor_name("hFB13 - 21% - Ctrl", "record") == "hFB13"
    assert donor_name("Ctrl", "Lifespan Study hFB1-m P14 run 2") == "hFB1"
    assert donor_name("Ctrl", "hFB12,13,14") == ""
    assert donor_name("hFB8-SURF1-21%", "hFB8,12") == "hFB8"


def test_only_next_oligomycin_stage_is_eligible_for_response():
    from repeat_fibroblast_respiration_columbia import stage_cycles

    assert stage_cycles(
        ["Calibration", "Baseline", "Oligomycin", "FCCP"], [0, 4, 3, 3]
    ) == ((2, 3, 4), (5, 6, 7))
    assert (
        stage_cycles(["Calibration", "Baseline", "FCCP + Oligomycin"], [0, 3, 3])
        is None
    )


def test_initial_preinjection_measurement_preceding_a_named_baseline_uses_real_next_stage():
    from repeat_fibroblast_respiration_columbia import stage_cycles

    assert stage_cycles(
        ["Calibration", "Initial Measurement", "Baseline", "Oligo", "FCCP"],
        [0, 1, 10, 3, 3],
    ) == ((9, 10, 11), (12, 13, 14))


def test_a_previously_exposed_calibration_date_cannot_be_promoted_to_held():
    from repeat_fibroblast_respiration_columbia import protected_dates

    assert protected_dates(
        {"d1": "calibration", "d2": "held", "d3": "held"}, {"d2"}
    ) == {"d1": "calibration", "d2": "previously_opened", "d3": "held"}


def test_calibration_cycle_sidecar_preserves_negative_and_missing_physical_repeats():
    from repeat_fibroblast_respiration_data import response_rows

    records = response_rows(
        {"a": {5: -2.0, 6: 4.0}}, ["a"], (5, 6, 7), with_cycles=True
    )
    assert records[0]["cycle0"] == -2 and records[0]["cycle1"] == 4
    assert np.isnan(records[0]["cycle2"]) and np.isnan(records[0]["response"])
