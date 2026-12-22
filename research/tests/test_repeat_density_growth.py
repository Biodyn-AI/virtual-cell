import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_density_growth_source import EARLY, assigned_rows, livecell_records


def test_scheduled_rows_exclude_retrospective_flags_and_duplicate_clocks():
    times = ["Elapsed", 0.0, 4.0, 12.02, 24.0, 36.0, 47.99, 72.0, "", 0.0]
    choice = assigned_rows(times, EARLY)
    assert choice == {0: 1, 12: 3, 24: 4, 36: 5, 48: 6}
    with pytest.raises(ValueError, match="Ambiguous"):
        assigned_rows(["time", 0, 11.9, 12.1, 24, 36, 48], EARLY)


def test_images_use_one_well_and_only_requested_clocks():
    from datetime import datetime, timedelta

    start = datetime(2018, 11, 29, 18, 40)

    def key(t):
        return "B2-1_" + (start + timedelta(hours=t)).strftime("%y%m%d_%H%M") + ".png"

    values = {key(t): (0 if t == 24 else t + 5) for t in EARLY}
    values[key(72)] = "unread held value"
    records = livecell_records("A549", values, EARLY)
    assert len(records) == 1
    assert records[0]["count24"] == 0
    assert records[0]["count48"] == 53
    assert "count72" not in records[0]
    assert records[0]["state"] == "density-unreported"


def test_density_competitors_predict_a_constant_and_use_no_future():
    import numpy as np
    import pandas as pd
    from repeat_density_growth_fit import density_rules

    frame = pd.DataFrame(
        {
            "site": ["a"] * 4,
            "plate": ["p"] * 4,
            "line": ["x"] * 4,
            "state": ["seed-2", "seed-2", "seed-9", "seed-9"],
        }
    )
    for clock in EARLY:
        frame[f"count{clock}"] = [0, 3, 10, 13]
    rules = density_rules(frame)
    assert len(rules) >= 6
    assert all(np.allclose(x, 0) for x in rules.values())


def test_score_keeps_dates_and_reselects_all_competitors():
    import numpy as np
    import pandas as pd
    from repeat_density_growth_score import acquisition_losses, paired_margins

    frame = pd.DataFrame(
        {"acquisition": ["a", "a", "b"], "plate": ["p", "p", "q"], "state": ["x"] * 3}
    )
    errors = np.array([[1.0, 0, 3], [1, 0, 3], [1, 3, 0]])
    dates, per_date = acquisition_losses(frame, errors)
    assert dates == ["a", "b"]
    assert np.array_equal(per_date, [[1, 0, 3], [1, 3, 0]])
    margins = paired_margins(per_date, 0, np.array([False, True, True]))
    assert sorted(margins.tolist()) == [-1, -1, 0.5, 0.5]


def test_independent_combinatorial_bounds_match_ordered_draws():
    import numpy as np
    from repeat_density_growth_audit import exact

    losses = np.array([[1.0, 0, 3], [1, 3, 0]])
    assert exact(losses, 0, [1, 2]) == [-1.0, -1.0, -1.0, 0.5]


def test_two_lab_success_requires_both_labs_and_no_numerically_identical_rival():
    from repeat_density_growth_score import both_labs_win, NOMINEES
    from repeat_density_growth_fit import SITES

    nominee = NOMINEES[0]

    def decision(ties=()):
        return {
            "log_change": {
                "nominees": {
                    nominee: {
                        "identical": list(ties),
                        "paired_all": {"adjusted_lower": 1e-14},
                    }
                }
            }
        }

    austin, sartorius = SITES.values()
    assert both_labs_win({austin: decision(), sartorius: decision()}, nominee)
    assert not both_labs_win(
        {austin: decision(["numerical twin"]), sartorius: decision()}, nominee
    )
    assert not both_labs_win({austin: decision()}, nominee)
