import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_score import exact_date_margins, measurements


def test_exact_date_distribution_includes_strongest_rival_reselection_and_counts_all_orderings():
    loss = np.array([[0.2, 0.1, 0.4], [0.2, 0.4, 0.1], [0.2, 0.4, 0.1]])
    got = exact_date_margins(loss, 0)
    import itertools

    all_scores = np.stack(
        [loss[list(draw)].mean(0) for draw in itertools.product(range(3), repeat=3)]
    )
    g = all_scores[:, 1:].min(1) - all_scores[:, 0]
    assert got["ordered_resamples"] == 27 and got["distinct_weights"] == 10
    assert np.isclose(got["min_margin"], g.min())
    assert np.isclose(got["probability_strict_positive"], np.mean(g > 1e-12))


def test_absent_or_nonpositive_late_reading_remains_in_issued_denominator():
    f = pd.DataFrame({"track_id": ["a", "b", "c"], "mass4": [5.0, 10.0, 10.0]})
    targets = pd.DataFrame({"track_id": ["a", "b"], "mass_at_4h": [10.0, -1.0]})
    y, ok, coverage = measurements(f, targets)
    assert np.allclose(y[ok], [1]) and coverage == {
        "issued": 3,
        "observed_positive": 1,
        "missing": 1,
        "nonpositive": 1,
    }


def test_each_competitor_gets_paired_physical_intervals_including_tied_forecasts():
    import itertools
    from repeat_dry_mass_score import paired_date_intervals

    loss = np.array([[0.2, 0.1, 0.2], [0.1, 0.2, 0.1], [0.2, 0.7, 0.2]])
    got = paired_date_intervals(loss, ["nominee", "moving", "tie"], 0, 0.02)
    ordered = np.asarray(
        [
            np.mean((loss[:, 1] - loss[:, 0])[list(k)])
            for k in itertools.product(range(3), repeat=3)
        ]
    )
    assert np.isclose(
        got["moving"]["lower95"], np.quantile(ordered, 0.025, method="inverted_cdf")
    )
    assert np.isclose(
        got["moving"]["upper95"], np.quantile(ordered, 0.975, method="inverted_cdf")
    )
    assert got["tie"]["upper95"] == got["tie"]["lower_family"] == 0.0


def test_matched_dry_mass_panels_keep_full_york_and_all_vehicle_backgrounds():
    from repeat_dry_mass_score import panels

    f = pd.DataFrame(
        {
            "line": ["MDA-MB-231", "MCF7", "MDA-MB-231"],
            "agent_name": ["none"] * 3,
            "background": ["untreated", "DMSO", "DMSO"],
        }
    )
    groups = panels(f, 25)
    assert groups["primary"].tolist() == [True, False, True]
    assert groups["all_eligible"].all()
    assert groups["background/DMSO"].tolist() == [False, True, True]
