import numpy as np
import pandas as pd
import pytest
from repeat_erythrocyte_volume_models import peer_values, physical_prediction, windows


def bag(identity, first, second, cohort="documented"):
    return {
        "id": identity,
        "site": "test",
        "medium": "SAGM",
        "cohort": cohort,
        "day1": 0.0,
        "day2": 7.0,
        "day3": 14.0,
        "mcv1": first,
        "mcv2": second,
        "mch1": 30.0,
        "mch2": 29.0,
    }


def test_peer_estimate_excludes_focal_and_unverified_extra_unit():
    frame = pd.DataFrame(
        [bag("a", 89, 90), bag("b", 88, 90), bag("extra", 30, 95, "unverified_S24")]
    )
    np.testing.assert_equal(
        peer_values(frame, np.array([1.0, 2.0, 65.0])), [2.0, 1.0, 1.5]
    )


def test_solid_volume_changes_are_separate_from_capacity_of_water():
    frame = pd.DataFrame([bag("a", 89, 90)])
    assert physical_prediction(frame, solid=1, individual=1, damping=1)[
        0
    ] == pytest.approx(90 + (1 + 0.735) * (90 - 0.735 * 29) / (89 - 0.735 * 30))
    assert physical_prediction(frame, solid=0, individual=1, damping=1)[
        0
    ] == pytest.approx(90 + 90 / 89)


def test_historical_windows_never_move_between_donors_or_ineligible_clocks():
    measures = []
    for identity in ("a", "b"):
        for t in (0, 7, 14, 30):
            measures.append(
                {
                    "id": identity,
                    "site": "test",
                    "medium": "SAGM",
                    "kind": "measured",
                    "day": t,
                    **{k: 80.0 for k in ("mcv", "rbc", "hct", "mch", "mchc", "hgb")},
                }
            )
    out = windows(pd.DataFrame(measures))
    assert out["id"].tolist() == ["a", "b"]
    assert out["day3"].tolist() == [14.0, 14.0]
