import numpy as np
import pandas as pd

from repeat_capacity_atp_contrast import contrast_forecast
from repeat_respiratory_capacity_model import capacity_physics


def test_linked_flux_allows_negative_conditional_oligomycin_effect():
    rng = np.random.default_rng(42)
    basal = rng.uniform(35, 80, 40)
    inhibited = rng.uniform(8, 24, 40)
    frame = pd.DataFrame(
        {
            "date": [str(i) for i in range(40)],
            "plate": [str(i) for i in range(40)],
            "donor": ["distinct" + str(i) for i in range(40)],
            "culture": ["c"] * 40,
        }
    )
    ex = pd.DataFrame(
        {
            "center": basal,
            "leak_center": inhibited,
            "deviation": np.zeros(40),
            "leak_deviation": np.zeros(40),
        }
    )
    before = ex.copy()
    observed = 4 + 2.5 * (basal - inhibited) + 0.4 * inhibited
    train, query = np.arange(30), np.arange(30, 40)
    masked = observed.copy()
    masked[query] = np.nan
    expected = contrast_forecast(frame, ex, masked, train, query)
    np.testing.assert_allclose(expected, observed[query], atol=1e-8)
    pd.testing.assert_frame_equal(ex, before)
    ordinary = capacity_physics(frame, ex, masked, train, query)["two_phase"]
    assert np.abs(ordinary - observed[query]).mean() > 2
