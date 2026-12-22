import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_growth_replication_score import group_weights, grouped_truth, paired_summary


def test_crossed_cluster_weights_preserve_hierarchical_point_metric():
    groups = pd.DataFrame({"plate": ["p", "p", "p", "q"], "drug": ["x", "x", "y", "x"]})
    w = group_weights(
        groups, np.array([[1, 1], [1, 1], [0, 2]]), np.array([[1, 1], [2, 0], [0, 2]])
    )
    np.testing.assert_allclose(w[0], [0.125, 0.125, 0.25, 0.5])
    np.testing.assert_allclose(w[1], [0.25, 0.25, 0, 0.5])
    assert np.isnan(w[2]).all()


def test_only_the_point_target_uses_the_group_mean_and_original_48_denominator():
    f = pd.DataFrame(
        {
            "site": ["lab"] * 3,
            "plate": ["p"] * 3,
            "line": ["x"] * 3,
            "drug": ["X"] * 3,
            "dose": [1] * 3,
            "cohort": ["first"] * 3,
            "acquisition": ["a", "b", "c"],
            "well": ["A1"] * 3,
            "count48": [1, 1, 1],
            "count72": [1, 3, 7],
        }
    )
    g = grouped_truth(f)
    np.testing.assert_allclose(g.observed, np.log2((11 / 3 + 1) / 2))


def test_family_adjusted_bound_reselects_the_best_equal_input_model():
    s = paired_summary(
        ["x", "a", "b"],
        "x",
        np.array([0.5, 0.55, 0.57]),
        np.array([[0.5, 0.6, 0.4], [0.4, 0.3, 0.5]]),
    )
    np.testing.assert_allclose(s["gain_interval_95"], [-0.1, -0.1])
    assert abs(s["gain"] - 0.05) < 1e-8


def test_mixed_physical_protocol_preserves_exact_target_when_every_run_agrees():
    from repeat_growth_replication_score import compare

    rows = []
    for plate, cohort, runs in [
        ("orig", "Nyman original", ["1", "2", "3"]),
        ("val", "Nyman validation", ["p"]),
    ]:
        for run in runs:
            for dose in (1.0, 10.0):
                rows.append(
                    {
                        "site": "Nyman",
                        "line": "A",
                        "drug": "D",
                        "dose": dose,
                        "plate": plate,
                        "cohort": cohort,
                        "acquisition": run,
                        "well": str(dose),
                        "count48": 9,
                        "count72": 19,
                    }
                )
    p = pd.DataFrame(rows)
    g = grouped_truth(p)
    pred = np.column_stack([np.ones(len(g)), np.zeros(len(g))])
    out = compare(["right", "other"], "right", pred, g, p, 110, 42)
    assert out["mae"] == 0 and out["gain_interval_95"] == [1.0, 1.0]


def test_absent_dose_in_one_draw_renormalizes_within_its_drug_and_plate():
    from repeat_growth_replication_score import supported_weights

    groups = pd.DataFrame({"plate": ["p", "p", "p", "q"], "drug": ["x", "x", "y", "x"]})
    observed = np.array([[True, False, True, True], [False, False, False, False]])
    w = supported_weights(groups, np.ones((2, 2), int), np.ones((2, 2), int), observed)
    np.testing.assert_allclose(w[0], [0.25, 0, 0.25, 0.5])
    assert np.isnan(w[1]).all()
