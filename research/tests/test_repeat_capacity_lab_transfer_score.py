import numpy as np
import pytest

from repeat_capacity_lab_transfer_score import read_columns


def test_method_columns_must_match_each_physical_well(tmp_path):
    p = tmp_path / "model.npz"
    np.savez(
        p, ids=["a", "b"], names=["direct", "residual"], values=[[1.0, 2.0], [3.0, 4.0]]
    )
    assert read_columns(p, ["a", "b"], "tree")["tree/residual"].tolist() == [2.0, 4.0]
    with pytest.raises(ValueError, match="well"):
        read_columns(p, ["b", "a"], "tree")
    np.savez(p, ids=["a", "b"], names=["a", "a"], values=np.ones((2, 2)))
    with pytest.raises(ValueError, match="columns"):
        read_columns(p, ["a", "b"], "tree")
