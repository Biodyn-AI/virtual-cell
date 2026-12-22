import numpy as np
import pytest
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_local import local_targets


def test_local_targets_align_by_physical_gene_and_reject_any_held_author_values():
    genes = ["G" + str(i) for i in range(100)]
    cal = [g for g in genes if role(g)][:2]
    query = next(g for g in genes if not role(g))
    panel = {
        "gene": np.array([cal[0], query, cal[1]]),
        "physical": np.array(["A", "B", "C"]),
        "anchor": np.array([True, False, True]),
    }
    source = {
        "gene": np.array(cal[::-1]),
        "physical": np.array(["C", "A", "B"]),
        "ms2_old": np.array([[0.3, 0.1, 0.2], [0.6, 0.4, np.nan]]),
    }
    expected = np.array([[0.4, np.nan, 0.6], [np.nan, np.nan, np.nan], [0.1, 0.2, 0.3]])
    np.testing.assert_equal(local_targets(panel, source, 2), expected)
    with pytest.raises(ValueError):
        local_targets(panel, source | {"gene": np.array([query, cal[1]])}, 2)
