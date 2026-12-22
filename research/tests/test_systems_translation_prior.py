from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import systems_translation_prior as prior


def test_unambiguous_canonical_ensembl_previous_and_alias_exclusion():
    entries = [
        dict(symbol="AA", status="Approved", ensembl_gene_id="ENSG00000000001",
             prev_symbol="A0|AB|AC|ZZ", alias_symbol="X"),
        dict(symbol="BB", status="Approved", ensembl_gene_id="ENSG00000000002",
             prev_symbol="AB", alias_symbol="AC"),
        dict(symbol="ZZ", status="Approved", ensembl_gene_id="", prev_symbol="", alias_symbol="")
    ]
    mapping = prior.names(entries, ["BB", "AA"])
    assert prior.resolve("AA", mapping) == prior.resolve("A0", mapping) == 1
    assert prior.resolve("ENSG00000000002.3", mapping) == 0
    assert prior.resolve("ENSG00000000002|BB", mapping) == 0
    for name in ("X", "ZZ", "AB", "AC", "ENSG00000000002|AA", "BB;AA", ""):
        assert prior.resolve(name, mapping) is None


def sample(rep, gene, levels=(1, 2, 4, 2, 2, 1), changes=(1, 0, -2)):
    return [rep, gene, *levels, *([None]*12), *changes]


def test_extract_ignores_duplicate_and_keeps_partial_pbs_even_without_pbs30():
    rows = [sample("A","X"), sample("B","X",(0,2,4,0,8,2),(None,None,None)),
            sample("A","Y"), sample("A","Y"), sample("B","Y"), sample("B","Z")]
    levels, authored, counts = prior.read_assay(rows, {"X":0, "Y":1}, 2)
    assert levels.shape == (2,2,3,2) and authored.shape == (2,3,2)
    np.testing.assert_equal(levels[1,:,:,0],[[0,2,4],[0,8,2]])
    assert np.isnan(levels[0,:,:,1]).all() and np.isnan(authored[0,:,1]).all()
    assert counts["ambiguous"] == 1 and counts["unknown"] == 1
    np.testing.assert_equal(prior.log_ratios(levels)[1,:,0], [np.nan,2,-1])


def test_pair_within_replicate_before_variation_and_strict_mask():
    first = np.array([[[1.,0.],[2.,-3.]],[[4.,1.],[5.,np.nan]]])
    second = np.array([[[3.,np.nan],[3.,-4.]],[[7.,0.],[6.,5.]]])
    out = prior.paired(first,second)
    np.testing.assert_equal(out["te_by_rep"], second-first)
    np.testing.assert_equal(out["te"], [[2.5,np.nan],[1,np.nan]])
    np.testing.assert_equal(out["te_valid"], [[True,False],[True,False]])
    np.testing.assert_allclose(out["te_sd"], [[np.sqrt(.5),np.nan],[0,np.nan]])
    assert out["rna_valid"][0,1] and not out["footprint_valid"][0,1]
    assert out["footprint_valid"][1,1] and not out["rna_valid"][1,1]


def test_workbook_numeric_error_ignored_and_unregistered_sheets_forbidden():
    f=BytesIO()
    with ZipFile(f,"w") as z:
        z.writestr("xl/worksheets/sheet1.xml",
                   '<worksheet><sheetData><row r="3"><c r="A3" t="s"><v>0</v></c>'
                   '<c r="C3"><v>2.5</v></c><c r="D3" t="e"><v>#N/A</v></c></row>'
                   '</sheetData></worksheet>')
    with ZipFile(f) as z:
        row, = list(prior.read_rows(z,1,["A"]))
        assert row[:4] == ["A", None, 2.5, None]
        with pytest.raises(ValueError):
            list(prior.read_rows(z,4,["A"]))


def test_reject_negative_tpm_infinite_and_unknown_replicate():
    for levels in ((-1,2,4,2,2,1), (float("inf"),2,4,2,2,1)):
        with pytest.raises(ValueError):
            prior.read_assay([sample("A","X",levels)],{"X":0},1)
    with pytest.raises(ValueError):
        prior.read_assay([sample("C","X")],{"X":0},1)


def test_pooled_author_te_is_a_separate_paired_subtraction():
    rows = [["A",1,2,3,4,1,0,3,-1,-3],["B",2,3,4,5,6,7,3,3,3]]
    values, diff, _ = prior.read_efficiency(rows, {"A":0, "B":1}, 2)
    np.testing.assert_equal(diff[:,0],[3,-1,-3])
    np.testing.assert_equal(values[1,:,0],[4,1,0])
    rows[0][7]=99
    with pytest.raises(ValueError):
        prior.read_efficiency(rows, {"A":0, "B":1}, 2)


def test_scale_guard_and_report_overlapping_support():
    x = np.array([1.0, np.nan, 2.0])
    verdict = prior.agreement(x, np.array([1.,np.nan,np.nan]))
    assert verdict["extra"] == 1 and verdict["shared"] == 1
    with pytest.raises(ValueError):
        prior.agreement(x,x+0.5)
