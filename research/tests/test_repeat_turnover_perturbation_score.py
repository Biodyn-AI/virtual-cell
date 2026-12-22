import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_score import contrast, difference, intervals


def test_difference_matches_by_gene_and_method_and_refuses_unissued_gene():
    a = {
        "ids": np.array(["A", "B", "X"]),
        "names": np.array(["m", "n"]),
        "values": np.array([[0.2, 0.3], [0.4, 0.5], [1, 1]]),
    }
    b = {
        "ids": np.array(["B", "A"]),
        "names": np.array(["n", "m"]),
        "values": np.array([[0.6, 0.8], [0.9, 0.3]]),
    }
    n, v = difference(a, b, np.array(["A", "B"]))
    assert n == ["m", "n"]
    np.testing.assert_allclose(v, [[0.1, 0.6], [0.4, 0.1]])
    with pytest.raises(ValueError):
        difference(a, b, np.array(["C"]))


def test_unpaired_culture_median_and_reselected_interval_preserve_missing_target():
    control = np.array([[0.1, 0.2], [0.4, 0.6], [0.3, np.nan], [0.5, np.nan]])
    perturbed = np.array([[0.3, 0.5], [0.2, 0.4], [np.nan, np.nan], [0.6, 0.7]])
    truth = contrast(control, perturbed, [0, 1], [0, 1])
    np.testing.assert_allclose(truth, [0.25, -0.2, np.nan, 0.15], equal_nan=True)
    ok = np.isfinite(truth)
    pred = np.c_[truth[ok], truth[ok] + 0.5, truth[ok] - 0.5]
    ci = intervals(
        control[ok], perturbed[ok], pred, np.array(["A", "B", "C"]), 0, 500, False
    )
    assert ci["draws"] > 450
    assert ci["reselected_ci95"][0] > 0
