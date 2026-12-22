import numpy as np
import pandas as pd
import pytest

from repeat_capacity_loading import loading_features, robust_forecast, paired_scores


def test_joint_load_recovers_relative_material_in_identical_cultures():
    rows = pd.DataFrame(
        {
            "date": ["d"] * 3,
            "plate": ["p"] * 3,
            "donor": ["a"] * 3,
            "culture": ["c"] * 3,
        }
    )
    for i in range(3):
        rows[f"basal{i}"] = [5.0, 10.0, 15.0]
        rows[f"leak{i}"] = [2.0, 4.0, 6.0]
    feature = loading_features(rows)
    np.testing.assert_allclose(feature.joint_load, [0.5, 1.0, 1.5])
    np.testing.assert_allclose(feature.culture_basal, 10.0)
    for col in rows.filter(regex="^(basal|leak)"):
        rows[col] = 0.0
    np.testing.assert_array_equal(loading_features(rows).joint_load, [1.0] * 3)


def test_robust_fit_preserves_a_known_no_intercept_flux_relationship():
    x = np.arange(1.0, 10.0).reshape(-1, 1)
    np.testing.assert_allclose(
        robust_forecast(x, 3 * x[:, 0], np.ones(9), [[5.0]]), [15.0]
    )


def test_bootstrap_reselects_the_best_competitor_on_each_date_draw():
    frame = pd.DataFrame(
        {"mechanistic_loading": [1.0, 1.0], "a": [0.0, 2.0], "b": [2.0, 0.0]}
    )
    checks = paired_scores(frame, 2)
    assert checks["strongest_gain_95"][0] == -1.0
    assert checks["strongest_gain_95"][1] == 0.0
    with pytest.raises(ValueError, match="nonfinite"):
        paired_scores(frame.assign(a=[0.0, np.nan]), 2)
