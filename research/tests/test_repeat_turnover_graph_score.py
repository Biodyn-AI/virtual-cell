import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_graph_score import connected, bootstrap, aggregate


def test_overlapping_complexes_must_share_a_block():
    groups = np.array(list("ABCDE"))
    b = connected(groups, {"1": ["A", "B"], "2": ["B", "C"], "3": ["D", "X"]})
    assert b[0] == b[1] == b[2] and b[3] != b[0] and b[4] != b[3]


def test_physical_cluster_differences_reselect_rivals():
    obs = np.tile(np.array([[0.25, 0.25]]), (12, 1))
    pred = np.c_[np.full(12, 0.25), np.full(12, 0.3), np.full(12, 0.4)]
    g = np.arange(12)
    summary = bootstrap(pred, obs, g, np.repeat(np.arange(4), 3), 0, 100)
    assert np.isclose(summary["ci95"][0], 0.05) and np.isclose(summary["ci95"][1], 0.05)
    assert np.isclose(aggregate(pred, obs, g)[1], 0.05)
