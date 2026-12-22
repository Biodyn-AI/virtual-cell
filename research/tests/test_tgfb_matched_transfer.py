from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_tgfb_matched_transfer import contrasts, compare_targets


def test_paired_interaction_cancels_independent_log_effects():
    log_amount = {"PBS": np.array([0., 1.]), "EGF": np.array([1., 2.]),
                  "TGFB": np.array([2., 4.]), "both": np.array([3., 5.])}
    delta = contrasts(log_amount)
    assert np.allclose(delta["interaction"], 0)
    assert np.allclose(delta["both_vs_EGF"], [2., 3.])
    assert "interaction" not in contrasts({k: v for k, v in log_amount.items() if k != "TGFB"})


def test_gene_equal_errors_and_small_gain_threshold():
    measured = {"A": [1., 3.], "B": [0., 0.]}
    scored = compare_targets(measured, {"A": 1.9, "B": .02}, ["A", "B"])
    assert scored["count"] == 2 and scored["wins_above_005"] == ["A"]
    assert np.isclose(scored["constant_mae"], 1.) and np.isclose(scored["model_mae"], .06)
    with pytest.raises(ValueError):
        compare_targets(measured, {"A": 0.}, ["A", "B"])
