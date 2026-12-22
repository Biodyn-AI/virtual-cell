from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def clocks(starts):
    n = len(starts)
    f = pd.DataFrame(
        {
            "track_id": ["a" + str(i) for i in range(n)],
            "study": "York",
            "site": "York",
            "line": "mda",
            "agent_name": "none",
            "acquisition": "day",
            "well": "B3",
            "field": "F2",
            "lineage": [str(i) for i in range(n)],
            "first_hours": starts,
            "final_early_hours": np.asarray(starts) + 2.0,
            "final_early_frame": np.round(np.asarray(starts) * 10).astype(int) + 20,
        }
    )
    for j in range(5):
        f["time" + str(j)] = j / 2
        f["mass" + str(j)] = (100 + np.arange(n)) * np.exp2(0.03 * j / 2)
    return f


def test_future_tracks_cannot_change_any_earlier_cell_numeric_input():
    from repeat_dry_mass_chronological import strict_features

    frame = clocks([0, 0, 0, 1, 7, 9, 13, 16])
    a, shape, full, _ = strict_features(frame)
    frame.loc[frame.first_hours >= 9, "mass4"] *= 3
    b, shape2, full2, _ = strict_features(frame)
    prefix = frame.first_hours < 9
    for name in a:
        np.testing.assert_array_equal(a[name][prefix], b[name][prefix])
    np.testing.assert_array_equal(shape[prefix], shape2[prefix])
    np.testing.assert_array_equal(full[prefix], full2[prefix])


def test_unknown_native_clock_prevents_cross_cell_information():
    from repeat_dry_mass_chronological import strict_features

    frame = clocks([0, 1, 2, 3])
    frame["first_hours"] = np.nan
    frame["final_early_hours"] = np.nan
    a, _, v, stats = strict_features(frame)
    frame.loc[2:, "mass4"] *= 4
    b, _, v2, _ = strict_features(frame)
    for k in a:
        np.testing.assert_array_equal(a[k][:2], b[k][:2])
    np.testing.assert_array_equal(v[:2], v2[:2])
    assert stats["tracks_using_fixed_prior"] == 4


def test_within_well_time_series_groups_never_cross_field_or_decision_frame():
    from repeat_dry_mass_chronos import blocks

    frame = clocks([0, 0, 1, 1, 1, 2])
    frame.loc[4, "field"] = "F3"
    for ids in blocks(frame, True):
        assert frame.iloc[ids].field.nunique() == 1
        assert frame.iloc[ids].final_early_frame.nunique() == 1


def test_unknown_clock_in_persisted_csv_never_forms_a_chronos_group():
    from repeat_dry_mass_chronos import blocks

    frame = clocks([0, 0, 1, 1])
    frame["final_early_frame"] = ["", "", 30, 30]
    groups = [a.tolist() for a in blocks(frame, True)]
    assert [0] in groups and [1] in groups and [2, 3] in groups
