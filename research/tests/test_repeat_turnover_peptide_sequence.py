import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_peptide_sequence import (
    amino_features,
    select_history,
    verify_git_blob,
)


def test_composition_matches_the_frozen_zero_flank_peptide_definition():
    values = amino_features(["AAK", "KAA"])
    assert values.shape == (2, 20)
    np.testing.assert_array_equal(values[0], values[1])
    assert values[0, 0] == pytest.approx(2 / 3)
    assert values[0, 8] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        amino_features(["AXK"])


def test_parent_and_peptide_are_verified_before_sequence_or_gene_transfer():
    import pandas as pd

    targets = pd.DataFrame(
        {
            "Cleaned_Peptidoform": ["AAK", "ASN", "AAM", "AAK"],
            "UniProt IDs": ["P1", "P1", "P2", "P3"],
            "Label loss_24h": [0.4, 0.7, 0.8, 0.5],
            "TurnoverRate_24h": [0.55, 0.2, 0.7, 0.5],
            "TurnoverRate_6h": [0.15, 0.2, 0.3, 0.1],
        }
    )
    refs = {"P1": ("G1", "MAAK"), "P2": ("G2", "KAAM"), "P3": ("G3", "VAAK")}
    out = select_history(targets, refs)
    assert out["sequence"].tolist() == ["AAM"]
    np.testing.assert_allclose(out["old24"], [0.3])
    np.testing.assert_allclose(out["old6"], [0.7])
    np.testing.assert_allclose(out["loss24"], [0.8])


def test_upstream_code_bytes_are_verified_before_the_author_module_can_run(tmp_path):
    p = tmp_path / "module.py"
    p.write_bytes(b"hello world\n")
    verify_git_blob(p, "3b18e512dba79e4c8300dd08aeb37f8e728b8dad")
    with pytest.raises(ValueError):
        verify_git_blob(p, "a" * 40)


def test_isoform_group_can_be_resolved_only_when_the_actual_backbone_matches_the_parent():
    import pandas as pd

    targets = pd.DataFrame(
        {
            "Cleaned_Peptidoform": ["ASR", "FFF", "MKR"],
            "UniProt IDs": ["P1-4;P1-2;P1", "P1-4;P1", "P1-4;P2-2"],
            "Label loss_24h": [0.4] * 3,
            "TurnoverRate_24h": [0.55] * 3,
            "TurnoverRate_6h": [0.1] * 3,
        }
    )
    refs = {"P1": ("G1", "MASRMKR"), "P2": ("G2", "MMKR")}
    out = select_history(targets, refs)
    assert out["sequence"].tolist() == ["ASR"]
