import numpy as np
import pandas as pd
import pytest
from repeat_erk_endpoint_score import check_same_inputs, historical_summary


def test_comparison_respects_physical_units_and_uses_previous_rival():
    name = "endpoint_residual/ensemble"
    records = pd.DataFrame(
        {
            "site": ["s"] * 4,
            "acquisition": ["a", "a", "a", "b"],
            "field": ["f", "f", "f", "g"],
            "minute": ["1", "1", "1", "1"],
        }
    )
    estimate = np.array([[0.0], [0.0], [0.0], [2.0]])
    out = historical_summary(
        records,
        [name],
        estimate,
        np.zeros(4),
        {"s": {"per_acquisition": {"a": {"old": 0.3}, "b": {"old": 0.8}}}},
    )
    assert out["s"]["mae"][name] == 1.0
    assert out["s"]["strongest"] == "parent/old"
    assert out["s"]["leave_one_acquisition_out"]["b"]["gain"] == pytest.approx(0.3)


def test_scoring_rejects_reordered_public_contexts(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, ids=["q"], train_ids=["a", "b"])
    np.savez(b, ids=["q"], train_ids=["b", "a"])
    with pytest.raises(ValueError, match="context"):
        check_same_inputs(a, b)
