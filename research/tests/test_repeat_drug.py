from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_drug import activity_shift, learn_blend, best_exposure
from repeat_drug_data import exact_drugs, hash_number


def test_potency_translation_is_monotone_and_stops_at_nonresponsive_floor():
    c = np.array([[[[0.7, 6.0, 0.2, 1.0]]], [[[0.9, 6.0, 1.0, 2.0]]]])
    diff = activity_shift(c, np.array([-1.0, 0.0, 1.0]))
    assert diff.shape == (2, 1, 3)
    assert diff[0, 0, 0] > 0 > diff[0, 0, 2]
    np.testing.assert_allclose(diff[:, 0, 1], 0)
    np.testing.assert_allclose(diff[1], 0)


def test_pilot_calibration_never_reads_nonpilot_responses_and_copes_with_missingness():
    candidate = np.array(
        [
            [[0.2, 0.0, -0.2], [0.4, 0.0, -0.4], [0.3, 0.0, -0.3]],
            [[0.2, 0.0, -0.2], [0.4, 0.0, -0.4], [0.3, 0.0, -0.3]],
        ]
    )
    baseline = np.full((2, 3), 0.5)
    y = np.array([[0.3, 0.1, 1e8], [0.7, np.nan, -1e8]])
    ix = best_exposure(
        baseline, y[:, :2], candidate, np.array([0, 1]), np.array([-1.0, 0.0, 1.0])
    )
    assert ix.tolist() == [2, 0]
    a = np.full((50, 2), 1.0)
    b = np.zeros((50, 2))
    assert np.min(learn_blend(a, b, a)) > 0.8


def test_ambiguous_source_structure_is_excluded():
    meta = pd.DataFrame(
        {
            "DrugID": ["CCLE.1", "CTRP.1", "CTRP.2", "CCLE.2", "CTRP.3"],
            "canSMILES": ["A", "A", "B", "C", "C"],
            "improve_chem_id": ["x", "x", "x", "y", "y"],
        }
    )
    assert exact_drugs(meta, "CCLE", "CTRP") == {"y"}
    assert hash_number("study", "PT-01") == hash_number("study", "PT-01")
