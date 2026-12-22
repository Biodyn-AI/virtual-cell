import numpy as np
import pandas as pd
import pytest

from repeat_erk_pulse_review import acquisition_inference, validate_bank, verify_seal


def test_joint_release_cannot_open_from_one_study_or_a_partial_field(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_seal(tmp_path)
    path = tmp_path / "incomplete.npz"
    np.savez(path, ids=["a", "b"], names=["candidate"], values=np.ones((2, 1)))
    with pytest.raises(ValueError, match="methods"):
        validate_bank(path, ["a", "b"], 2)
    with pytest.raises(ValueError, match="roster"):
        validate_bank(path, ["b", "a"], 1)


def test_exact_two_acquisition_reselection_and_repeatability_limits():
    score = pd.DataFrame(
        {"project": [1.0, 1.0], "a": [0.0, 2.0], "b": [2.0, 0.0]}, index=["one", "two"]
    )
    p = acquisition_inference(score, "project")
    assert p["bootstrap_support"] == 4
    assert p["strongest_reselected_95"][0] < 0.0
    assert p["strongest_reselected_95"][1] == 0.0
    assert p["independent_acquisitions"] == 2


def test_named_roster_rejects_replacement_even_at_the_right_size(tmp_path):
    path = tmp_path / "rival.npz"
    np.savez(path, ids=["a"], names=["wrong"], values=[[0.0]])
    with pytest.raises(ValueError, match="method"):
        validate_bank(path, ["a"], {"registered"})


def test_seal_must_bind_physical_inputs_and_both_prediction_fields(tmp_path):
    import json
    from repeat_erk_pulse_review import VARIANTS

    panels = {
        k: {"methods": sum(v.values()), "sites": {"Warsaw_Bern": 2, "Curie": 1}}
        for k, v in VARIANTS.items()
    }
    (tmp_path / "joint_seal.json").write_text(
        json.dumps({"panels": panels, "files": {}})
    )
    with pytest.raises(ValueError, match="missing"):
        verify_seal(tmp_path)


def test_omitting_each_acquisition_reselects_the_strongest_rival():
    s = pd.DataFrame(
        {"project": [1.0, 1.0], "a": [0.0, 2.0], "b": [2.0, 0.0]}, index=["one", "two"]
    )
    report = acquisition_inference(s, "project")
    assert report["leave_one_acquisition_out"]["one"]["strongest"] == "b"
    assert report["leave_one_acquisition_out"]["two"]["gain"] == -1.0
    assert report["acquisition_comparison"]["one"]["nominee_rank"] == 2


def test_field_coverage_includes_fully_missing_fields():
    from repeat_erk_pulse_review import coverage

    frame = pd.DataFrame(
        {"field": ["x", "x", "x", "y"], "minute": [2, 2, 4, 2], "track": [1, 2, 1, 1]}
    )
    row = coverage(frame, np.array([True, False, True, False]))
    assert row["x"] == {
        "issued": 3,
        "measured": 2,
        "issued_tracks": 2,
        "measured_tracks": 1,
        "issued_events": 2,
        "measured_events": 2,
    }
    assert row["y"]["measured_events"] == 0


def test_part_rosters_have_the_registered_size_and_allow_an_exact_match(tmp_path):
    from repeat_erk_pulse_review import PRIMARY, registered_names

    for method, count in PRIMARY.items():
        assert len(registered_names(method)) == count
    path = tmp_path / "rival.npz"
    np.savez(path, ids=["a"], names=["right"], values=[[0.0]])
    assert validate_bank(path, ["a"], {"right"})[0] == ["right"]


def test_published_solver_files_are_bound_to_the_source_archive(tmp_path):
    import json
    from repeat_erk_pulse_review import verify_published_equations

    folder = tmp_path / "repro/curie_published_ode"
    folder.mkdir(parents=True)
    (folder / "publisher_files.json").write_text(
        json.dumps({"archive_sha256": "wrong", "files": {}})
    )
    (tmp_path / "source_physical.json").write_text(
        json.dumps(
            {"Curie": {"files": {"SimulationScripts.zip": {"sha256": "official"}}}}
        )
    )
    with pytest.raises(ValueError, match="published archive"):
        verify_published_equations(tmp_path)


def test_family_threshold_can_be_supplied_without_changing_paired_results():
    dates = pd.DataFrame(
        {"n": [1.0, 1.0, 1.0], "r": [1.0, 2.0, 3.0]}, index=["a", "b", "c"]
    )
    usual = acquisition_inference(dates, "n")
    median = acquisition_inference(dates, "n", family_alpha=0.5)
    assert median["paired_95"] == usual["paired_95"]
    assert median["family_adjusted_lower"] == 1.0
