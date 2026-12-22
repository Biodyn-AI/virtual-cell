from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multitask_carbon_transfer import ridge


def test_a_known_condition_can_disambiguate_identical_metabolite_inputs():
    rng = np.random.default_rng(6)
    x = np.tile(rng.normal(size=(8, 3)), (2, 1))
    condition = np.repeat([0, 1], 8)
    full = np.column_stack((x, condition))
    y = (x[:, :1] + condition[:, None])
    measured = ridge(full, y, full[[0, 8]], 1e-5)
    np.testing.assert_allclose(measured[1] - measured[0], 1, atol=1e-4)
    forecasts = ridge(x, y, x[[0, 8]], 1e-5)
    np.testing.assert_allclose(forecasts[1], forecasts[0])
