import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_forecast import apply_kinetics, physical_weights, shapes


def test_weights_give_repeated_descendants_only_one_family_share():
    tracks = pd.DataFrame(
        {
            "acquisition": ["A", "A", "A", "A", "B"],
            "well": ["W", "W", "W", "Q", "K"],
            "lineage": ["d", "d", "e", "f", "g"],
        }
    )
    np.testing.assert_allclose(
        physical_weights(tracks), [0.0625, 0.0625, 0.125, 0.25, 0.5]
    )


def test_constant_fraction_growth_projects_correctly_on_irregular_native_clocks():
    t = np.array([[0, 0.49, 1.02, 1.51, 2.01], [0, 0.5, 1.01, 1.51, 2.0]])
    m = np.array([7, 9])[:, None] + 0.025 * t
    shape = shapes(t, m)
    np.testing.assert_allclose(shape["history/log_ols"], (4 - t[:, -1]) * 0.025)
    fit = {
        "mean_velocity": 0.025,
        "persistence_hours": 2.0,
        "variance": [0.001, 0.001, 0.02],
    }
    y = apply_kinetics(t, m, fit, np.array([0.025, 0.025]))
    np.testing.assert_allclose(y, (4 - t[:, -1]) * 0.025)


def test_full_trajectory_statistics_cannot_enter_early_feature_frame():
    tracks = pd.DataFrame({"count72": [10], "mass_future": [34]})
    from repeat_dry_mass_forecast import read_early

    with pytest.raises(ValueError, match="future"):
        read_early(tracks)


def test_batched_irregular_clock_projection_equals_original_scalar_conditional_expectation():
    from repeat_dry_mass_forecast import irregular_kinetics
    from repeat_dry_mass import conditional_change

    rng = np.random.default_rng(16)
    t = np.c_[np.zeros(53), rng.uniform(0.4, 0.6, (53, 4)).cumsum(1)]
    m = rng.normal(6, 0.2, t.shape)
    mu = rng.uniform(-0.05, 0.05, len(t))
    fit = {"persistence_hours": 2.0, "variance": [0.02, 0.04, 0.03]}
    actual = irregular_kinetics(t, m, fit, mu)
    expected = [
        conditional_change(a, b, 4.0, c, 2.0, fit["variance"])
        for a, b, c in zip(t, m, mu, strict=True)
    ]
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
