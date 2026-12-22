from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_protein import calibrated, anchored_residual


def test_partner_prediction_uses_designated_links_only():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(90, 4))
    y = np.c_[1.5 * a[:, 0], -2 * a[:, 3]]
    link = np.array([[1, 0], [0, 0], [0, 0], [0, 1.0]], bool)
    query = rng.normal(size=(8, 4))
    predicted = anchored_residual(a, y, query, link)
    changed = query.copy()
    changed[:, 1] += 50.0
    np.testing.assert_array_equal(predicted, anchored_residual(a, y, changed, link))
    assert np.corrcoef(predicted[:, 0], query[:, 0])[0, 1] > 0.99


def test_calibrated_does_not_use_test_values():
    rng = np.random.default_rng(25)
    p = rng.normal(size=(20, 4))
    y = 4.0 + 2.0 * p[:10]
    y[0, 0] = np.nan
    got = calibrated(p[:10], y, p[10:])
    assert got.shape == (10, 4) and np.isfinite(got).all()
