import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_physical_loss_can_cross_the_birth_only_floor_and_ignores_future():
    from death_benchmark_counts import prefix

    t = np.arange(0, 53, 4)
    live = np.where(t <= 16, 100.0, 100 - 4 * (t - 16))
    dead = np.where(t <= 16, 2.0, 2 + 4 * (t - 16))
    a = prefix(t, live, dead, 24)
    live[t > 24] = 1000
    dead[t > 24] = 2000
    b = prefix(t, live, dead, 24)
    assert np.allclose(a["both"], b["both"])
    assert a["physical"]["birth_only"] >= 0 and a["physical"]["physical_loss"] < 0


def test_shared_aliases_are_refused_and_graded_fold_inverts_reported_gr():
    from death_benchmark_counts import aliases, match_name, grade_fold

    found = aliases(["Palbociclib (PD-0332991) HCl", "Sorafenib", "Sorafenib Tosylate", "Paclitaxel"])
    assert match_name("palbociclib", found) == "Palbociclib (PD-0332991) HCl"
    assert match_name("Taxol", found) == "Paclitaxel"
    assert match_name("Sorafenib", found) is None
    assert grade_fold(0, 24) == 1 and grade_fold(1, 24) == 8
    assert grade_fold(-1, 24) == 0


def test_folds_depend_on_compound_identity_not_study():
    from death_benchmark_counts import fold, normalize

    assert fold("Etoposide") == fold("Etoposide")
    assert normalize("BI-2536") == normalize("BI2536")


def test_external_count_predictions_ignore_post_origin_counts_and_transfer_rates():
    from death_benchmark_counts import external_count_predictions

    t = np.arange(0, 101, 2)
    live = 100 * np.exp(-0.01 * t)
    dead = 105 - live
    a = external_count_predictions(t, live, dead, 45, 94, 2, 1)
    live[t > 45] = 9000
    dead[t > 45] = 800
    b = external_count_predictions(t, live, dead, 45, 94, 2, 1)
    assert a["complete_stanford"] != b["complete_stanford"]
    assert all(a[m] == pytest.approx(b[m]) for m in a if m != "complete_stanford")
    assert a["target_log_trend"] == pytest.approx(2 ** (-49 / 45))
    assert a["constant"] == pytest.approx(1)


def test_missing_future_dead_observations_do_not_remove_live_endpoint():
    from death_benchmark_counts import visits

    t = np.arange(0, 73, 4)
    live = np.ones(len(t)) * 100
    dead = np.zeros(len(t))
    dead[t > 24] = np.nan
    row = visits(dict(time=t, records={"x": (live, dead)}), 24)["x"]
    assert row["end"] == 100 and np.isnan(row["d1"])
