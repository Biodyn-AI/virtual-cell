from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_normalize_each_assay_separately_and_keep_raw_scale():
    from review_myc_paired_rna_protein_scale import residual
    # Within each assay reference folds are 2^x. Median differences and the
    # difference of the two medians disagree for these deliberately skewed pairs.
    protein = {"MYC": 5., "A": 1., "B": 3., "C": 7.}
    rna = {"MYC": 3., "A": 1., "B": 5., "C": 4.}
    score = residual(protein, rna, ["A", "B", "C"])
    assert score["raw_P_over_R"] == 4.
    assert score["centered_P_over_R"] == 8.
    shifted = residual({g: x + 2 for g, x in protein.items()},
                       {g: y - 1 for g, y in rna.items()}, ["A", "B", "C"])
    assert shifted["centered_P_over_R"] == 8.
    with pytest.raises(ValueError):
        residual(protein, rna, ["MYC", "B"])
    with pytest.raises(ValueError):
        residual(protein, rna, ["A", "A"])


def test_pooled_fold_uses_original_positive_abundances_and_separate_cultures():
    from review_myc_paired_rna_protein_scale import rna_contrast
    samples = {"p1": {"MYC": 1}, "p2": {"MYC": 9}, "e1": {"MYC": 10}}
    assert rna_contrast(samples, ["p1", "p2"], ["e1"], ["MYC"]) == {"MYC": 1.}
    with pytest.raises(ValueError):
        rna_contrast(samples, ["p1"], ["p1"], ["MYC"])
