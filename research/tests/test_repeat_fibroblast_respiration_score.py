from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_a_tied_rival_prevents_a_positive_margin_in_every_resample():
    from repeat_fibroblast_respiration_score import comparison

    f = pd.DataFrame(
        {
            "date": ["d1", "d1", "d2", "d2"],
            "donor": ["x", "y", "x", "y"],
            "plate": ["p", "p", "q", "q"],
            "well": ["a", "b", "a", "b"],
        }
    )
    predictions = np.array([[1.0, 1.0, 2.0], [1, 1, 3], [2, 2, 1], [2, 2, 4]])
    report, _, _ = comparison(
        f,
        np.array([1.0, 1.0, 2.0, 2.0]),
        predictions,
        ["ours", "tied", "other"],
        "ours",
        seed=31,
        draws=128,
    )
    assert report["point_margin"] == 0 and report["strongest_rival"] == "tied"
    assert report["uncertainty"]["crossed_dates_donors"]["margin_q025"] == 0
    assert (
        report["uncertainty"]["dates"]["paired"]["tied"]["probability_margin_positive"]
        == 0
    )


def test_plate_replicates_within_one_donor_do_not_overweight_that_donor():
    from repeat_fibroblast_respiration_score import comparison

    f = pd.DataFrame(
        {
            "date": ["d"] * 4,
            "donor": ["x", "x", "x", "y"],
            "plate": ["p", "p", "q", "p"],
            "well": ["a", "b", "a", "c"],
        }
    )
    p = np.array([[0, 1], [2, 2], [5, 4], [12, 7.0]])
    report, _, _ = comparison(
        f, np.zeros(4), p, ["ours", "rival"], "ours", seed=32, draws=64
    )
    assert report["mae"]["ours"] == 7.5 and report["mae"]["rival"] == 4.875
