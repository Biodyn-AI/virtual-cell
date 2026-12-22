from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_covariance import kernel_blocks, project, alternatives


def test_additive_kernels_are_positive_and_extend_to_new_rows():
    x = np.random.default_rng(411).normal(size=(28, 30))
    ka, kb = kernel_blocks(x, x, x)
    for k in ka:
        np.testing.assert_allclose(ka[k], ka[k].T, atol=1e-11)
        assert np.linalg.eigvalsh(ka[k]).min() > -1e-8
        train, test = project(ka[k], kb[k], 28)
        np.testing.assert_allclose(train @ train.T, ka[k], atol=1e-6)
        np.testing.assert_allclose(train, test, atol=1e-12)


def test_conditional_covariance_forecasts_all_outputs():
    rng = np.random.default_rng(11)
    d = rng.normal(size=(38, 22))
    n = rng.normal(size=(38, 8))
    g = np.arange(38) % 3
    y = 0.4 * d[:, :8] + n
    forecasts = alternatives(d[:29], n[:29], g[:29], y[:29], d[29:], n[29:], g[29:])
    assert all(v.shape == (9, 8) and np.isfinite(v).all() for v in forecasts.values())
