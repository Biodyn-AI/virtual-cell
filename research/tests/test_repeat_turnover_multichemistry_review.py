import numpy as np
import pytest
from repeat_turnover_multichemistry_review import native_matrix, physical_reference


def test_native_recalculation_collapses_charge_then_backbone_before_clipping():
    first = (
        ["A", "A", "A", "A", "B"],
        ["ONE", "ONE", "TWO", "THREE", "FOUR"],
        [0.0, 0.8, 0.9, 1.4, -0.5],
    )
    second = (["B"], ["FOUR"], [0.7])
    fractions, counts = native_matrix(["B", "A", "C"], [first, second])
    np.testing.assert_allclose(
        fractions, [[0, 0.7], [0.9, np.nan], [np.nan, np.nan]], equal_nan=True
    )
    np.testing.assert_array_equal(counts, [[1, 1], [3, 0], [0, 0]])
    with pytest.raises(ValueError, match="permitted"):
        native_matrix(["B"], [first])


def test_repeat_reference_is_gene_weighted_and_excludes_other_clinical_groups():
    names = ["nominee", "constant"]
    pred = np.array([[0.2, 0.8], [0.6, 0.8], [0.1, 0.8]])
    obs = np.array([[0, 0.2, 1.0], [0.6, 0.6, 0.0], [0.4, np.nan, 0.7]])
    ref = physical_reference(pred, obs, ["one", "one", "two"], names)
    assert ref["one"]["genes"] == 2
    assert ref["one"]["observations"] == 4
    assert ref["one"]["other_physical_mae"] == pytest.approx(0.1)
    assert ref["one"]["method_mae"]["nominee"] == pytest.approx(0.05)
    assert ref["two"]["genes"] == 0
