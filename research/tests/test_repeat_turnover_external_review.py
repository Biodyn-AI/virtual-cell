import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_external_review import physical_scores


def test_omitting_corrected_donor_can_change_leader_and_denominator():
    genes = np.array(["G1", "G2", "G3"])
    physical = ["Do108", "Do109", "Do4150"]
    measurements = np.array(
        [[0.4, 0.9, 0.4], [0.2, np.nan, np.nan], [np.nan, 0.8, np.nan]]
    )
    forecasts = np.array([[0.4, 0.6], [0.2, 0.2], [0.4, 0.8]])
    out = physical_scores(
        genes,
        forecasts,
        measurements,
        ["candidate", "competitor"],
        "candidate",
        physical,
    )
    assert out["best"] == "competitor" and out["n"] == 3
    donor_out = out["leave_out"]["Do109"]
    assert donor_out["rank"] == 1 and donor_out["n"] == 2
    assert donor_out["scores"]["candidate"] == pytest.approx(0)
    assert out["physical_repeat"]["proteins"] == 1
    assert out["physical_repeat"]["mean_other_dishes"] == pytest.approx(1 / 3)


def test_resampling_cluster_and_dish_reselects_winner_each_draw():
    from repeat_turnover_external_review import cluster_interval

    groups = np.array(["a", "b", "c"])
    units = np.array(["ab", "ab", "c"])
    v = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]])
    forecast = np.column_stack((v[:, 0], v[:, 0] + 0.1, v[:, 0] - 0.2))
    expected = cluster_interval(forecast, v, groups, units, 0, 100)
    assert expected["units"] == 2 and expected["largest_unit"] == 2
    assert expected["gain95"] == pytest.approx([0.1, 0.1])
