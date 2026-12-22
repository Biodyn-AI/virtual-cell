"""A cross-assay reference panel must give genes equal weight and exclude modified forms."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_myc_protein_per_rna_panel import reference_antibodies, center_target


def test_keep_only_one_unmodified_antibody_for_each_gene():
    def row(name, gene, site="NA"):
        return dict(MDD_style=name, Symbols=gene, Sites=site)
    rows=[row("c-Myc","MYC"),row("A","A"),row("A-2","A"),row("B","B"),
          row("B_pS65","B","S65"),row("C-cleaved","C"),row("DK","D K")]
    assert reference_antibodies(rows) == {"MYC":"c-Myc","B":"B"}


def test_center_myc_against_other_genes_on_log_scale():
    # A common 2-fold protein/RNA shift cancels, while the target-specific 3-fold remains.
    rows = {"MYC": dict(protein_log2=3.584962500721156, rna_fold=2, min_mean_tpm=8),
            "A": dict(protein_log2=1, rna_fold=1, min_mean_tpm=7),
            "B": dict(protein_log2=2, rna_fold=2, min_mean_tpm=2),
            "C": dict(protein_log2=7, rna_fold=1, min_mean_tpm=.5)}
    summary=center_target(rows,1)
    assert summary["reference_genes"]==["A","B"]
    assert summary["reference_median_fold"]==2
    assert summary["MYC_relative_to_panel_median"]==pytest.approx(3)
    assert summary["reference_fraction_at_or_below_MYC"]==1
