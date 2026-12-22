import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_replicate_growth_independent import weights, summary


def test_forecast_winner_is_reselected_within_each_draw_and_technical_doses_share_weight():
    p = np.asarray(["p1", "p1", "p1", "p2"])
    d = np.asarray(["a", "a", "b", "b"])
    out = weights(p, d, np.array([[1, 1], [0, 2]]), np.array([[1, 1], [2, 0]]))
    np.testing.assert_array_equal(out[0], [0.125, 0.125, 0.25, 0.5])
    assert np.isnan(out[1]).all()
    z = summary(
        ["A", "B", "C"],
        "A",
        np.array([2.0, 3.0, 3.0]),
        np.array([[2.0, 1.0, 4.0], [2.0, 4.0, 1.0]]),
    )
    assert z["gain"] == 1.0 and z["gain_interval_95"] == [-1.0, -1.0]
