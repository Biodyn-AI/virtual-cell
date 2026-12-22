import pandas as pd
import pytest
from repeat_drug_aml_registry import choose_specimens, resolve_specimens


def test_sequencing_ids_must_point_to_same_physical_specimen():
    mapping = pd.DataFrame(
        [["p", "a", "s1", "d1", "r1"], ["p", "a", "s2", "d2", "r2"]],
        columns=[
            "patientId",
            "dbgap_subject_id",
            "labId",
            "dbgap_dnaseq_sample",
            "dbgap_rnaseq_sample",
        ],
    )
    good = pd.DataFrame(
        [["a", "d1", None]],
        columns=["dbgap_subject_id", "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"],
    )
    assert resolve_specimens(good, mapping).specimen.tolist() == ["s1"]
    good["dbgap_rnaseq_sample"] = "r2"
    with pytest.raises(ValueError, match="disagree"):
        resolve_specimens(good, mapping)


def test_one_specimen_per_donor_count_then_id_and_deterministic_split():
    frame = pd.DataFrame(
        [
            ["x", "p", "b", "a"],
            ["x", "p", "b", "b"],
            ["x", "p", "a", "a"],
            ["x", "p", "a", "b"],
            ["x", "q", "s", "a"],
            ["x", "q", "t", "a"],
            ["x", "q", "t", "b"],
        ],
        columns=["site", "patient", "specimen", "drug"],
    )
    selected = choose_specimens(frame, {"a", "b"})
    assert set(zip(selected.patient, selected.specimen)) == {("p", "a"), ("q", "t")}
    assert 0 < selected.loc[selected.training, "patient"].nunique() < 2
    assert selected.groupby("patient").training.nunique().max() == 1
