import pandas as pd
import pytest
from repeat_drug_aml_followup_registry import passing_primary_plates


def test_control_filter_resolves_plates_by_specimen_and_physical_plate():
    measurements = pd.DataFrame(
        {"sampleID": ["a", "b"], "plateID": ["p", "p"], "wellID": ["A01", "A01"]}
    )
    controls = pd.DataFrame(
        {
            "sampleID": ["a", "b"],
            "plateID": ["p", "p"],
            "plate_above_0.3sdev": [True, False],
        }
    )
    assert passing_primary_plates(measurements, controls).sampleID.tolist() == ["b"]
    with pytest.raises(ValueError, match="Unknown"):
        passing_primary_plates(measurements, controls.iloc[:1])


def test_held_centers_missing_from_requested_source_rows():
    from repeat_drug_aml_followup_assay import allowed_keys

    cohort = pd.DataFrame(
        [
            {
                "lab": "Oslo",
                "patient": "21",
                "specimen": "s21",
                "source_drug": "d",
                "dose": [0.001, 0.01, 0.1, 1.0, 10.0],
                "training": False,
            },
            {
                "lab": "Oslo",
                "patient": "73",
                "specimen": "s73",
                "source_drug": "d",
                "dose": [0.001, 0.01, 0.1, 1.0, 10.0],
                "training": True,
            },
        ]
    )
    measured = allowed_keys(cohort, False)
    truth = allowed_keys(cohort, True)
    center = ("Oslo", "21", "s21", "d", 0.1)
    assert center not in measured and truth == {center: (0, 2)}
    assert len(measured) == 9 and ("Oslo", "73", "s73", "d", 0.1) in measured


def test_author_plate_qc_precedes_specimen_choice():
    from repeat_drug_aml_followup_assay import primary_roster

    curves = []
    for specimen, drugs in [("A", ["x", "y"]), ("B", ["x", "y", "z"])]:
        for drug in drugs:
            for dose in [0.01, 0.1, 1, 10, 100]:
                curves.append(
                    {
                        "patientID": "p",
                        "sampleID": specimen,
                        "Drug": drug,
                        "concentration": dose,
                        "plateID": specimen,
                        "Unit": "μM",
                        "diagnosis": "AML",
                    }
                )
    controls = pd.DataFrame(
        {
            "sampleID": ["A", "B"],
            "plateID": ["A", "B"],
            "plate_above_0.3sdev": [False, True],
        }
    )
    keep = primary_roster(
        pd.DataFrame(curves), controls, {d: d for d in ["x", "y", "z"]}
    )
    assert keep.specimen.tolist() == ["A", "A"] and set(keep.drug) == {"x", "y"}


def test_history_excludes_all_old_held_outcomes_and_unmatched_drugs():
    import numpy as np
    from repeat_drug_aml_followup_assay import add_history

    new = {
        "training": np.array([True, False]),
        "drug": np.array(["a", "a"]),
        "target_train": np.array([0.5, np.nan]),
        "registry_index": np.array([0, 1]),
    }
    old = {
        "training": np.array([True, True, False]),
        "drug": np.array(["a", "b", "a"]),
        "target_train": np.array([0.7, 0.3, 9999.0]),
        "registry_index": np.array([6, 7, 8]),
    }
    combined = add_history(new, old)
    np.testing.assert_equal(combined["target_train"], [0.7, 0.5, np.nan])
    np.testing.assert_equal(combined["registry_index"], [-1, 0, 1])
