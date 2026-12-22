from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_isoform_specificity_checks_noncanonical_chains_and_other_genes_with_il_equivalence():
    from review_myc_flip_long import peptide_matches
    canonical = "ABCDEIPQRR"
    products = [("t1",canonical), ("t2",canonical), ("short","ABCDE"),
                ("other","XLPQX"), ("variant","ABCDELPQRR")]
    hits = peptide_matches(["ABCDE","IPQ","QRR","NOP"], products, canonical)
    assert hits["ABCDE"]["alternative_transcripts"] == ["short","variant"]
    assert hits["IPQ"]["alternative_transcripts"] == ["other","variant"]
    assert hits["QRR"]["alternative_transcripts"] == ["variant"]
    assert hits["NOP"]["in_canonical"] is False
    assert peptide_matches(["QRR"], products[:-1], canonical)["QRR"]["alternative_transcripts"] == []


def test_ratio_of_arm_means_and_even_reference_median():
    from review_myc_flip_long import contrast
    samples = {s:{"refs":{"r":a,"s":b},"tpm":{"canonical":stock,"total":stock*2}} for s,a,b,stock in
               [("a",2,2,1),("b",2,2,3),("c",8,2,4),("d",8,2,6)]}
    row = contrast([["a","c"],["b","d"]],samples)
    assert row["reference_fold"] == pytest.approx(2)
    assert row["canonical"]["fold"] == pytest.approx(2.5)
    assert row["canonical"]["centered_fold"] == pytest.approx(1.25)
    samples["a"]["tpm"]["canonical"]=0
    assert contrast([["a","c"]],samples)["canonical"]["fold"] is None
