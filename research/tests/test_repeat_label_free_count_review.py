import numpy as np
import pytest
from repeat_label_free_count_review import assistants, combine


def test_union_of_method_banks_preserves_identical_rivals_and_exact_order(tmp_path):
    p = tmp_path / "a.npz"
    q = tmp_path / "b.npz"
    np.savez(p, ids=["a", "b"], names=["m"], values=[[2.0, 4.0]])
    np.savez(q, ids=["a", "b"], names=["m"], values=[[2.0, 4.0]])
    names, v = combine({"one": p, "two": q}, ["a", "b"])
    assert names == ["one:m", "two:m"] and np.array_equal(v[0], v[1])
    with pytest.raises(ValueError):
        combine({"one": p}, ["b", "a"])


def test_reader_comparison_keeps_both_references():
    compare = assistants([2, 4], [1, 3], [2, 5])
    assert compare["n"] == 2 and compare["reader1_vs_union_count_mae"] == 1
    assert compare["reader2_vs_union_count_mae"] == 0.5
