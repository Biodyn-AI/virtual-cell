import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_source import early_panels, evidence_rows, late_permissions


def test_sparse_enrollment_is_global_disjoint_hierarchical_and_never_joins_unobserved_pairs():
    p1 = {
        "channel_traces": [
            ["A", "a", 6, 2],
            ["D", "d", 9, 0],
            ["E", "e", 8, 2],
            ["X", "x", 6, 2],
            ["K", "k1", 2, 3],
            ["K", "k2", 2, 3],
        ],
        "peptide_ratios": [["A", "a", 0.6], ["K", "k1", 0.7], ["K", "k2", 0.6]],
        "source_search": {"status": "eligible"},
    }
    p2 = {
        "channel_traces": [["A", "a", 2, 2], ["D", "d", 0, 8], ["E", "e", 2, 6]],
        "peptide_ratios": [["A", "a", 0.8]],
        "source_search": {"status": "eligible"},
    }
    p3 = {
        "channel_traces": [["A", "z", 1, 3]],
        "peptide_ratios": [],
        "source_search": {"status": "eligible"},
    }
    rows = pd.DataFrame(
        evidence_rows(p1, 0, 1) + evidence_rows(p2, 0, 2) + evidence_rows(p3, 1, 1)
    )
    primary, expanded = early_panels("bcell", rows, {"K"}, {"K", "X"})
    assert primary["ids"].tolist() == ["A", "E"]
    assert primary["stratum"].tolist() == ["one_pair", "envelope_only"]
    assert primary["direct_fraction"][0, 0] == pytest.approx(0.7)
    assert primary["envelope_fraction"][1, 0] == pytest.approx((0.8 + 0.25) / 2)
    assert primary["early"][0, 1] == pytest.approx(0.25)
    assert primary["direct_peptides"][0, 0] == 1 and np.isnan(primary["early"][1, 1])
    assert expanded["ids"].tolist() == ["A", "E", "X"] and expanded[
        "globally_disjoint"
    ].tolist() == [True, True, False]
    with pytest.raises(ValueError, match="original"):
        early_panels("bcell", rows, set(), {"X"})


def test_unsupported_search_cannot_emit_a_weak_observation():
    p = {
        "channel_traces": [["A", "a", 10, 0]],
        "peptide_ratios": [],
        "source_search": {"status": "unavailable_original_search"},
    }
    with pytest.raises(ValueError, match="unavailable"):
        evidence_rows(p, 0, 1)


def test_sparse_local_and_held_roles_fail_closed_before_reading_any_later_assay(
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        late_permissions(tmp_path, "madrid", "local")
    with pytest.raises(FileNotFoundError):
        late_permissions(tmp_path, "madrid", "truth")
    with pytest.raises(ValueError, match="stage"):
        late_permissions(tmp_path, "madrid", "other")


def test_sparse_physical_targets_are_disjoint_and_missing_peptides_are_never_imputed():
    from repeat_turnover_sparse_source import late_panel

    panel = {
        "ids": np.array(["A", "B", "C"]),
        "anchor": np.array([True, False, True]),
        "early": np.full((3, 4), 0.6),
        "physical": np.array(["rep1", "rep2", "", ""]),
    }
    out = late_panel(panel, [{"A": 0.4}, {"A": 0.6}], {"A", "C"}, "local")
    np.testing.assert_equal(
        out["late_cal"],
        np.array([[0.4, 0.6, np.nan, np.nan], [np.nan] * 4, [np.nan] * 4]),
    )
    with pytest.raises(ValueError, match="roster"):
        late_panel(panel, [{}, {}], {"B"}, "local")
