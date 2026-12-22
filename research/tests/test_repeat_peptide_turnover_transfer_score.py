import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_transfer_score import loss_uncertainty, validate_bank


def test_seal_requires_identical_order_and_exact_calibration_roster():
    z = {
        "ids": np.array(["A", "B"]),
        "anchors": np.array(["X"]),
        "names": np.array(["m"]),
        "values": np.array([[0.2], [0.4]]),
    }
    validate_bank(z, np.array(["A", "B"]), np.array(["X"]))
    with pytest.raises(ValueError):
        validate_bank(z, np.array(["B", "A"]), np.array(["X"]))
    with pytest.raises(ValueError):
        validate_bank(z, np.array(["A", "B"]), np.array(["X", "Y"]))
    z["values"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_bank(z, np.array(["A", "B"]), np.array(["X"]))


def test_paired_uncertainty_reselects_the_strongest_method_in_every_draw():
    truth = np.array([[0.4, 0.4], [0.6, 0.6], [0.5, 0.5], [0.4, np.nan]])
    pred = np.c_[[0.4, 0.6, 0.5, 0.4], [0.4, 0.9, 0.8, 0.7], [0.7, 0.6, 0.5, 0.7]]
    out = loss_uncertainty(
        truth, pred, ["one", "one"], ["G1", "G2", "G3", "G4"], 0, 300, 42
    )
    assert out["probability_strict_positive"] <= 1
    assert out["lower_family"] >= 0
    assert len(out["paired_ci95"]) == 3
    np.testing.assert_array_equal(out["paired_ci95"][0], [0, 0])
