import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_local_ablation import split_landmark


def test_local_history_sets_are_exact_disjoint_subsets_and_query_is_preserved():
    a = dict(
        train_X=np.arange(12.0).reshape(6, 2),
        train_y=np.arange(6.0),
        train_prior=np.zeros(6),
        source_row=np.array(["u", "v"]),
        test_X=np.ones((2, 2)),
        test_prior=np.ones(2),
    )
    h, l = split_landmark(a, 4)
    assert h["train_y"].tolist() == [0, 1, 2, 3] and l["train_y"].tolist() == [4, 5]
    assert np.array_equal(h["test_X"], a["test_X"]) and np.array_equal(
        l["source_row"], a["source_row"]
    )
    with pytest.raises(ValueError, match="number"):
        split_landmark(a, 5)
