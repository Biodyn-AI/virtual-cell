import numpy as np
import pandas as pd
from repeat_mass_continuation_models import field_chance, measurements, positive_hazard


def test_field_end_is_estimated_entirely_from_calibration_and_decreases_with_clock():
    training = pd.DataFrame(
        {
            "site": ["A"] * 6,
            "decision_hours": [1, 2, 3, 4, 5, 6],
            "field_imaged": [1, 1, 1, 0, 0, 0],
        }
    )
    query = pd.DataFrame({"site": ["A"] * 3, "decision_hours": [0, 3.5, 8]})
    p = field_chance(training, query, np.ones(6))
    assert np.all(np.diff(p) < 0) and 0 < p[-1] < p[0] < 1


def test_crowding_and_motion_are_independent_of_coordinate_origins():
    r = {
        "site": "Utah",
        "drug": "docetaxel",
        "dose_uM": 1.0,
        "landmark": 8,
        "decision_hours": 35,
        "nearest_um": 20,
        "neighbors_40um": 5,
        "recent_matching_fraction": 1.0,
        "recent_link_checks": 5,
    }
    for i in range(5):
        r.update(
            {
                f"time{i}": i * 0.5 - 2,
                f"mass{i}": 400 + i,
                f"area{i}": 1000 - i,
                f"x{i}": 2 * i,
                f"y{i}": 3 * i,
            }
        )
    r2 = dict(r)
    for i in range(5):
        r2[f"x{i}"] += 1000
        r2[f"y{i}"] -= 10
    features, _, groups = measurements(pd.DataFrame([r, r2]))
    np.testing.assert_allclose(features.iloc[0], features.iloc[1])
    assert set(groups) == {"motion", "crowding", "optical"}


def test_hazard_model_respects_retention_range_and_nonnegative_risk_effects():
    x = np.arange(20).reshape(-1, 1) / 10
    labels = np.array([1] * 11 + [0] * 9)
    p = positive_hazard(
        np.ones((20, 1)),
        x,
        labels,
        np.ones(20),
        np.ones((2, 1)),
        np.array([[0.1], [1.8]]),
        0.05,
    )
    assert 0 < p[1] < p[0] < 1
