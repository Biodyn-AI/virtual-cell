import io
import numpy as np
from repeat_rna_splicing_replay import csv_sum, sparse_sum, eligible_ids


def test_original_csv_ignores_other_clocks_and_removes_duplicate_ids():
    source = io.StringIO(
        "Gene_Id,A,B,C\nENSG00000000001.1,5.0,X,7.00\nENSG00000000002,4,X,9\nENSG00000000002.1,4,X,9\n"
    )
    v = csv_sum(source, [["C"], ["A"]])
    assert v == {"ENSG00000000001": [7, 5]}


def test_recover_unlabeled_by_subtraction_from_independent_total_layer():
    v = sparse_sum(np.array([0, 2, 0]), np.array([4, 3, 7]), 3)
    np.testing.assert_array_equal(v, [11, 0, 3])
    assert eligible_ids(
        {"A": [4, 18, 0, 0, 6, 14, 0, 0], "B": [9, 10, 8, 2, 100, 100, 10, 10]}
    ) == ["A"]
