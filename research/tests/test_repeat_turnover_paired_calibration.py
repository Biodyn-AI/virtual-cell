import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_native_late_rows_must_belong_to_registered_anchors():
    from repeat_turnover_paired_calibration import load_backbones

    source = {
        "gene": np.array(["A", "B"]),
        "sequence": np.array(["APK", "BPK"]),
        "old": np.array([0.5, 0.9]),
    }
    with pytest.raises(ValueError, match="calibration gene"):
        load_backbones(source, {"A"}, True)
    early = load_backbones(source, {"A"}, False)
    assert early.index.tolist() == [("A", "APK")]


def test_detection_weights_do_not_convert_missing_peptides_into_zero_targets():
    from repeat_turnover_paired_calibration import weighted_median

    assert weighted_median([0.2, 0.7, 0.9], [0.05, 0.9, 0.05]) == 0.7
    assert np.isclose(weighted_median([0.2, 0.7], [1, 1]), 0.45)


def test_out_of_fold_gene_ignores_its_own_late_peptide_and_protein_responses():
    from repeat_turnover_paired_calibration import fit

    rng = np.random.default_rng(42)
    n = 64
    gene = np.repeat(np.arange(n), 4)
    culture = np.tile([0, 0, 1, 1], n)
    source = {
        "ids": np.array([f"G{i}" for i in range(n)]),
        "X": rng.random((len(gene), 5)),
        "gene_X": rng.random((n, 4)),
        "parent": gene,
        "series": culture,
        "has_assay": np.ones(len(gene), bool),
        "matched_late": rng.random(len(gene)),
        "late": rng.random((n, 2)),
    }
    source["matched_late"][::3] = np.nan
    first = fit(source)
    hidden = first["fold"] == 0
    source["late"][hidden] = 1
    source["matched_late"][hidden[gene]] = 0.01
    second = fit(source)
    assert np.array_equal(first["values"][hidden], second["values"][hidden])


def test_original_peptide_names_are_a_feature_axis_independent_of_gene_roles():
    from repeat_turnover_paired_calibration_controls import anchor_panel

    source = {
        "anchor": np.array([1, 0, 1], bool),
        "ids": np.array(["A", "B", "C"]),
        "measures": np.array(["intensity", "spread"]),
        "measured": np.zeros((3, 2)),
        "y": np.array([0.5, np.nan, 0.3]),
        "X": np.ones((3, 4)),
        "q": np.full(3, 0.8),
        "focus": np.zeros((3, 4)),
        "peptide_X": np.ones((3, 8)),
    }
    values = anchor_panel(source, np.array(["A", "C"]))
    assert values["measures"].tolist() == ["intensity", "spread"]
    assert values["ids"].tolist() == ["A", "C"] and values["measured"].shape == (2, 2)
