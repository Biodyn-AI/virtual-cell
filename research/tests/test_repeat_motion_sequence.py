import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion_sequence import forecasts


def test_last_step_forecast_and_absolute_coordinate_invariance():
    rng = np.random.default_rng(42)
    pos = rng.normal(size=(5, 7, 2))

    def last_step(batch):
        return batch[:, -1] - batch[:, -2]

    base = forecasts(pos, last_step)
    shifted = forecasts(pos + np.array([111.4, 32.0]), last_step)
    for k in base:
        np.testing.assert_allclose(base[k], shifted[k], atol=1e-10)
    for mode in ("raw", "aligned"):
        np.testing.assert_allclose(
            base[f"chronos2/{mode}/positions"], pos[:, -1] - pos[:, -2], atol=1e-10
        )
        np.testing.assert_allclose(
            base[f"chronos2/{mode}/steps"], np.diff(pos, 2, axis=1)[:, -1], atol=1e-10
        )
