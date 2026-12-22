import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_score import assess, blend
from repeat_matrix_viability import NOMINEE


def test_complete_case_pair_weight_and_sign():
    bank = {
        NOMINEE: np.array([3.0, 3.0, 0.0]),
        "a": np.array([3.0, 3.0, 1.0]),
        "b": np.array([6.0, 6.0, 0.0]),
    }
    meta = {
        "pair": np.array(["p", "p", "q"]),
        "line": np.array(["a", "b", "a"]),
        "plate": np.array(["1", "2", "3"]),
        "experiment": np.array(["X", "X", "Y"]),
    }
    r = assess(bank, np.zeros(3), meta, "Sanger", 200)
    assert r["scores"][NOMINEE]["mae"] == 1.5
    assert r["gain"] == 0.5
    assert r["best"] == "a"
    with pytest.raises(ValueError):
        assess(
            {**bank, "b": np.array([6.0, 6.0, np.nan])},
            np.zeros(3),
            meta,
            "Sanger",
            200,
        )


def test_nominee_has_documented_fixed_blend():
    bank = {
        "trees/average": np.array([3.0]),
        "extra/direct": np.array([1.0]),
        "boost/direct": np.array([1.0]),
    }
    for base in ("direct", "expected", "interaction_coons"):
        for orient in ("original", "averaged"):
            bank[f"tabicl/{base}/{orient}/median"] = np.array(
                [2.0 if base == "interaction_coons" else 1.0]
            )
    out = blend(bank)
    assert out[NOMINEE].item() == 2.5
    assert out["ablation/direct_tabicl_direct_trees"].item() == 1
