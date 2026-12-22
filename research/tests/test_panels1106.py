import gzip

import pytest

from scripts.panels1106 import coverage, dense_index, group_counts, match, sparse_index


def test_do_not_credit_ambiguous_genes_or_impute_missing_features():
    assert coverage(["A", "A", "B", "D", "X"], {"visible": ["A", "B"], "hidden": ["C", "D"]}) == {
        "features": 5, "visible": 1, "hidden": 1, "other_unique": 1
    }


def test_group_counts_ignore_unassigned_and_preserve_minimum():
    assert group_counts(["a"] * 20 + ["b"] * 19 + [""] * 30) == {"groups": 2, "with_20_cells": 1}


def test_one_to_one_join_does_not_assume_row_order():
    assert match(["a", "b"], ["b", "a"]) == {"matched": 2, "unused_columns": 0, "same_order": False}
    assert match(["a", "b"], ["b"])["unused_columns"] == 1
    for invalid in [["a", "a"], ["a", "c"], [""]]:
        with pytest.raises(ValueError):
            match(["a", "b"], invalid)
    with pytest.raises(ValueError):
        match(["a", "a"], ["a"])


def test_matrix_metadata_only(tmp_path):
    with gzip.open(tmp_path / "table.gz", "wt") as stream:
        stream.write("one,two\nA,not_read,not_read\nB,not_read,not_read\n")
    assert dense_index(tmp_path / "table.gz") == (["A", "B"], ["one", "two"])
    with gzip.open(tmp_path / "library_matrix.mtx.gz", "wt") as stream:
        stream.write("%%MatrixMarket matrix coordinate integer general\n% comment\n1 2 4\nnever parse this\n")
    with gzip.open(tmp_path / "library_features.tsv.gz", "wt") as stream:
        stream.write("ENSG00000001\tgene\tGene Expression\n")
    with gzip.open(tmp_path / "library_barcodes.tsv.gz", "wt") as stream:
        stream.write("one\ntwo\n")
    assert sparse_index(tmp_path, "library_") == (["gene"], ["one", "two"])
    with gzip.open(tmp_path / "library_barcodes.tsv.gz", "at") as stream:
        stream.write("three\n")
    with pytest.raises(ValueError):
        sparse_index(tmp_path, "library_")


def test_tag_crosswalk_preserves_controls_and_drops_unknown():
    from scripts.panels1106 import crosswalk
    labels = ["CONTROL_CD3_1", "CONTROL_CD3_2", "A） _CD3", "unknown"] * 20
    tags = ["CONTROL_CD3", "CONTROL_CD3", "A)_CD3"]
    expected = {"groups": 3, "with_20_cells": 3, "controls": 2, "excluded_cells": 20}
    assert crosswalk(labels, tags) == expected
    with pytest.raises(ValueError):
        crosswalk(labels, tags[1:])
    with pytest.raises(ValueError):
        crosswalk(labels + ["Unidentified"], tags)


def test_do_not_count_capture_probes_as_rna(tmp_path):
    with gzip.open(tmp_path / "matrix.mtx.gz", "wt") as stream:
        stream.write("3 1 4\n")
    with gzip.open(tmp_path / "features.tsv.gz", "wt") as stream:
        stream.write("ENSG000001\tgene\tGene Expression\n2\ttag\tMultiplexing Capture\n")
        stream.write("myB1\tmyB1\tGene Expression\n")
    with gzip.open(tmp_path / "barcodes.tsv.gz", "wt") as stream:
        stream.write("one\n")
    assert sparse_index(tmp_path, "") == (["gene"], ["one"])
