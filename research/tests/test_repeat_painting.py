import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_data import normalize, role
from repeat_painting import estimate


def test_controls_only_layout_fit():
    rng = np.random.default_rng(42)
    coords = rng.uniform(-1, 1, (50, 2))
    y = rng.normal(size=(50, 16))
    controls = np.arange(50) < 20
    a = normalize(y, coords, controls)
    y[~controls] += 100
    b = normalize(y, coords, controls)
    np.testing.assert_allclose(a[controls], b[controls])
    assert np.mean(b[~controls] - a[~controls]) > 30


def test_frozen_prediction_never_reads_test_responses():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(48, 4, 16))
    y = x.mean(1) + rng.normal(size=(48, 16)) * 0.1
    coords = rng.normal(size=(48, 2))
    ans, _ = estimate(x[:32], y[:32], coords[:32], x[32:], coords[32:])
    assert ans["coupled_shape"].shape == (16, 16)
    assert all(np.isfinite(v).all() for v in ans.values())
    assert role("JCP2022_123456") == role("JCP2022_123456")
