import numpy as np
import pytest
from repeat_erythrocyte_oxygen_ablation import reference_free_on_paired_ids


def test_matches_physical_order_across_domains_and_retains_all_population_methods():
    labels, values = reference_free_on_paired_ids(
        ["b", "c"],
        ["c", "extra", "b"],
        ["curve", "tree"],
        np.array([[11, 12, 13], [14, 15, 16]]),
    )
    assert labels == ["without_reference/curve", "without_reference/tree"]
    np.testing.assert_array_equal(values, [[13, 11], [16, 14]])


def test_rejects_an_ambiguous_specimen_and_a_missing_issued_id():
    with pytest.raises(ValueError, match="Duplicate"):
        reference_free_on_paired_ids(["a"], ["a", "a"], ["x"], np.array([[0, 1]]))
    with pytest.raises(ValueError, match="Missing"):
        reference_free_on_paired_ids(["b"], ["a"], ["x"], np.array([[0]]))
