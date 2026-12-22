import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_score import (
    crossed_means,
    panel_cells,
    run_targets,
    summarize,
)


def test_crossed_draw_reweights_compounds_inside_each_physical_plate():
    plate, drug = np.array(["a", "a", "a", "b"]), np.array(["x", "x", "y", "x"])
    cube = panel_cells(np.array([[0.0], [2.0], [5.0], [8.0]]), plate, drug)
    unit = np.array([[1, 1], [1, 1], [0, 2], [0, 2]])
    chem = np.array([[1, 1], [2, 0], [1, 1], [0, 2]])
    estimates = crossed_means(cube, unit, chem)[:, 0]
    np.testing.assert_allclose(estimates[:3], [5.5, 4.5, 8.0])
    assert np.isnan(estimates[3])


def test_run_target_uses_common_issued_normalization_and_paired_sensitivity():
    group = pd.DataFrame(
        {
            "group": [0, 0, 1, 1],
            "acquisition": ["x", "y"] * 2,
            "count48": [1, 3, 7, 7],
            "count72": [3, 7, 15, 7],
        }
    )
    fixed, paired = run_targets(group, np.array([2.0, 7.0]), np.array([[2, 0], [1, 1]]))
    np.testing.assert_allclose(fixed[0], np.log2([4 / 3, 2]))
    np.testing.assert_allclose(paired[0], [1, 1])
    np.testing.assert_allclose(fixed[1], paired[1])


def test_comparison_reselects_best_rival_each_draw():
    summary = summarize(
        ["frozen", "one", "two"],
        "frozen",
        np.array([2.0, 2.5, 3.0]),
        np.array([[2.0, 1.0, 4.0], [2.0, 4.0, 1.0]]),
    )
    assert summary["rank"] == 1
    assert summary["best_rival"] == "one"
    assert summary["gain"] == 0.5
    assert summary["gain_interval_95"] == [-1.0, -1.0]
