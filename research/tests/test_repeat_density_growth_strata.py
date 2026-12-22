import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_density_growth_strata import decline_counts, strata


def test_exact_halving_includes_boundary_and_excludes_already_empty():
    observed = np.array([4.0, 0.0, 2.0, 10.0, 0.0])
    earlier = np.array([8.0, 0.0, 8.0, 8.0, 4.0])
    forecast = np.array([4.001, 0.0, 3.0, 3.0, 0.0])
    assert decline_counts(earlier, observed, forecast) == {
        "eligible": 4,
        "actual": 3,
        "predicted": 3,
        "true_positive": 2,
        "false_positive": 1,
        "false_negative": 1,
    }


def test_baseline_clock_and_true_state_partitions_keep_lowest_density_distinct():
    frame = pd.DataFrame(
        {
            "state": ["seed-2", "seed-2", "density-unreported"],
            "count48": [0.0, 0.0, 4.0],
            "count72": [2, 0, 4],
        }
    )
    masks = dict(strata(frame))
    assert masks["seed/seed-2"].tolist() == [True, True, False]
    assert masks["status48/empty"].tolist() == [True, True, False]
    assert masks["outcome/zero72"].tolist() == [False, True, False]


def test_component_interval_uses_whole_dates_and_preserves_a_reversal():
    from repeat_density_growth_strata import component_bounds

    # Loss difference of ablation minus original is +2 on date A and -0.5 on B.
    point = component_bounds(np.array([2.0, -0.5]))
    assert point["gain"] == 0.75
    assert point["adjusted_lower"] == -0.5
    assert point["upper95"] == 2.0
    assert point["ordered_date_draws"] == 4
