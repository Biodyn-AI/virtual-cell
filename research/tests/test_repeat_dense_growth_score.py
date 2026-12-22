import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_score import balanced_loss, bootstrap, group_truth


def test_equal_plate_then_drug_weights_with_all_states_intact():
    g = pd.DataFrame(
        dict(
            plate=["a", "a", "a", "b"],
            drug=["x", "x", "y", "x"],
            acquisition=["a", "a", "a", "b"],
        )
    )
    loss = np.array([[0, 1], [2, 1], [5, 1], [4, 1]], float)
    assert np.allclose(balanced_loss(g, loss), [3.5, 1.0])
    # Exactly four ordered draws of two complete physical units.
    draws = bootstrap(g, loss, mode="exact_cultures")
    assert np.allclose(draws[:, 0], [3, 3.5, 3.5, 4])
    assert np.all(draws[:, 1] == 1)


def test_group_truth_refuses_to_change_issued_physical_members():
    g = pd.DataFrame(
        dict(group_id=["g", "h"], physical_members=[2, 1], count48=[5.0, 3.0])
    )
    late = pd.DataFrame(
        dict(
            group_id=["g", "g", "g", "h"],
            well=["A", "B", "C", "A"],
            eligible=[1, 1, 0, 1],
            count72=[4.0, np.nan, 999.0, 7.0],
        )
    )
    out = group_truth(g, late)
    assert np.isnan(out.count72.iloc[0]) and out.count72.iloc[1] == 7
    assert out.n_finite72.tolist() == [1, 1]
    with pytest.raises(ValueError, match="roster"):
        group_truth(g, late.iloc[1:])
