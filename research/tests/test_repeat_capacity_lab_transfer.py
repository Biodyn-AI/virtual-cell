import json
import numpy as np
import pandas as pd
import pytest

from repeat_capacity_lab_transfer import (
    history_rows,
    join_prefix,
    registry_group_label,
    verify_transfer,
)


def test_native_group_lookup_uses_only_the_enrolled_culture():
    culture = "IMR90_U6_Rep1"
    native = {"Lost_Cells_or_Blank", "IMR90_U6_1", "WI38_U6_1"}
    assert registry_group_label(culture, native) == "IMR90_U6_1"
    assert registry_group_label(culture, native | {culture}) == culture
    assert registry_group_label("WI38_Alu_Rep1", native) == "WI38_Alu_Rep1"


def test_training_labels_are_eligible_pre_receiving_measurements():
    rows = pd.DataFrame(
        {
            "well_id": ["m1", "m2", "m3"],
            "lab": ["Munich"] * 3,
            "date": ["20140101"] * 3,
            "donor": ["01"] * 3,
            "plate": ["P"] * 3,
            "role": ["calibration", "held", "calibration"],
            "challenge_evidence": ["published", "published", "conflicting_reagent"],
        }
    )
    labels = pd.DataFrame({"well_id": ["m1", "m3"], "response": [22.0, 66.0]})
    accepted, calibration = history_rows(rows, labels)
    assert accepted.well_id.tolist() == calibration.well_id.tolist() == ["m1"]
    assert accepted.donor.tolist() == ["Munich/01"]
    with pytest.raises(ValueError, match="held"):
        history_rows(rows, pd.DataFrame({"well_id": ["m2"], "response": [2.0]}))


def test_external_calibration_dates_are_predictions_and_six_inputs_required():
    roster = pd.DataFrame(
        {
            "well_id": ["a", "b"],
            "basal0": [4.0, 1.0],
            "basal1": [5.0, 2.0],
            "basal2": [6.0, 3.0],
            "role": ["calibration", "held"],
        }
    )
    cycles = pd.DataFrame(
        {
            "well_id": ["a", "b"],
            "cycle0": [3.0, 1.0],
            "cycle1": [4.0, np.nan],
            "cycle2": [5.0, 2.0],
            "response": [4.0, 1.5],
        }
    )
    panel = join_prefix(roster, cycles)
    assert panel.well_id.tolist() == ["a"]
    assert panel.role.tolist() == ["held"]
    assert panel.loc[0, "leak2"] == 5.0
    assert "response" not in panel
    with pytest.raises(ValueError, match="roster"):
        join_prefix(roster, cycles.iloc[:1])


def test_transfer_release_binds_both_laboratories_and_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_transfer(tmp_path)
    (tmp_path / "joint_seal.json").write_text(json.dumps({"banks": {}, "files": {}}))
    with pytest.raises(ValueError, match="laboratories"):
        verify_transfer(tmp_path)
