import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_nuclear import plate_fit, model_bank


def test_local_calibration_preserves_unknown_plate_prior():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 4))
    y = 2 * x[:, [0]] - x[:, [1]]
    g = np.repeat([0, 1], 30)
    global_y = np.zeros_like(y)
    xt = x[:3]
    pred = plate_fit(x, y, g, global_y, xt, [2, 0, 1], np.zeros((3, 1)), 4)
    assert pred[0, 0] == 0
    assert np.isfinite(pred).all()


def test_model_needs_only_nuclei_and_donor_at_issue():
    rng = np.random.default_rng(163)
    x = rng.normal(size=(76, 16))
    n = rng.normal(size=(76, 8))
    y = x[:66, :8] + n[:66]
    g = np.arange(76) % 3
    a, p = model_bank(x[:66], n[:66], g[:66], y, x[66:], n[66:], g[66:])
    assert a["source_body"].shape == (10, 8)
    assert all(np.isfinite(v).all() for v in [*a.values(), *p.values()])
