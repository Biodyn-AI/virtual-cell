import numpy as np
import pytest
from scripts.groups1122 import mapping, unique_rows, profiles, prepare


def test_identifiers_and_duplicate_exclusion():
    entries = [("A", "ENSG1", "1"), ("B", "ENSG2", "2"), ("C", "ENSG2", "3")]
    lookup = mapping(entries)
    loc = unique_rows(["A", "ENSG1.2", "ENSG2", "2", "fake", "3"], lookup)
    assert loc == {"B": 3, "C": 5}
    assert unique_rows(["ENSG1.32", "B"], lookup) == {"A": 0, "B": 1}


def test_only_shared_genes_across_headerless_files():
    lookup = mapping([("A", "", ""), ("B", "", ""), ("C", "", "")])
    names, values = profiles([("one", ["B", "A"], [1, 2]), ("two", ["C", "A", "B"], [3, 4, 5])], lookup)
    assert names == ["A", "B"]
    np.testing.assert_equal(values, [[2, 1], [4, 5]])
    with pytest.raises(ValueError):
        profiles([("one", ["A"], [1]), ("one", ["A"], [3])], lookup)


def test_depth_held_values_and_rejection():
    rows = np.column_stack([np.arange(1, 11), np.arange(10), np.ones(10)])
    x, y = prepare(["A", "B", "C"], rows, ["A", "B"], minimum=1)
    original = x.copy()
    rows[:, 1] *= 17
    x, y = prepare(["A", "B", "C"], rows, ["A", "B"], minimum=1)
    np.testing.assert_equal(original, x)
    with pytest.raises(ValueError):
        prepare(["A", "B", "C"], rows, ["A", "B"], minimum=2)
    duplicate = rows.copy()
    duplicate[1] = duplicate[0]
    with pytest.raises(ValueError):
        prepare(["A", "B", "C"], duplicate, ["A", "B"], minimum=1)
    rows[0, 2] = 0
    with pytest.raises(ValueError):
        prepare(["A", "B", "C"], rows, ["A", "B"], minimum=1)


def test_exact_panel_symbol_retained_if_missing_from_current_dictionary():
    lookup = mapping([("A", "ENSG1", "1")], ["A", "old"])
    assert unique_rows(["ENSG1.2", "old"], lookup) == {"A": 0, "old": 1}
