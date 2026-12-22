import numpy as np
import pytest
from repeat_turnover_babraham_agreement import compare_group


def test_uses_the_named_physical_and_same_gene_in_any_row_order():
    groups = {
        "gene": np.array(["C", "A", "B", "D"]),
        "physical": np.array(["B", "A"]),
        "early": np.array([[0.9, 0.8], [0.9, 0.2], [0.9, 0.4], [0.9, np.nan]]),
    }
    native = {"genes": {"A": 0.1, "B": 0.3, "C": 0.7, "D": 0.5}}
    out = compare_group(native, groups, "A")
    assert out["matched_genes"] == 3 and out["group_observed_genes"] == 3
    assert out["spearman"] == pytest.approx(1) and out[
        "median_signed_native_minus_group"
    ] == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        compare_group(native, groups | {"gene": np.array(["C", "A", "A", "D"])}, "A")
