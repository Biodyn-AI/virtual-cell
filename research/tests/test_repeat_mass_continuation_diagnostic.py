import numpy as np
import pandas as pd
import pytest
from repeat_mass_continuation_diagnostic import components, physical_weights


def test_weights_respect_every_physical_level_and_brier_identity():
    frame = pd.DataFrame(
        [("a", "D", "one"), ("a", "D", "one"), ("a", "D", "two"), ("b", "E", "one")],
        columns=["date", "drug", "well"],
    )
    weight = physical_weights(frame)
    np.testing.assert_allclose(weight, [0.125, 0.125, 0.25, 0.5])
    y = np.array([0, 0, 1, 1])
    p = np.array([0.72, 0.2, 0.9, 0.5])
    row = components(p, y, weight)
    direct = np.sum(weight * np.square(p - y))
    assert row["brier"] == pytest.approx(direct)
    assert row["bias_squared"] + row["prediction_variance"] + row[
        "outcome_variance"
    ] + row["negative_twice_covariance"] == pytest.approx(direct)
