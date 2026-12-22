import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_timed_score import select_candidate, assess


def test_minimax_all_development_sites():
    e = {
        "a": {"a": 0.20, "b": 0.13, "ref": 0.2},
        "b": {"a": 0.15, "b": 0.19, "ref": 0.15},
    }
    assert select_candidate(e, ("a", "b"), "ref") == "a"


def test_one_physical_acquisition_and_multiple_families():
    y = np.linspace(0.1, 0.8, 20)
    p = np.c_[y, y + 0.08]
    genes = np.array([f"g{i}" for i in range(len(y))])
    s = assess(["project", "rival"], p, y[:, None], genes, {}, "project", 200)
    assert s["scored"] == 20 and s["physical"] == 1 and s["rank"] == 1
    assert np.isclose(s["gain"], 0.08)
    assert np.isclose(s["uncertainty"]["gene"]["lower"], 0.08)
    assert s["omit_physical"] == []
