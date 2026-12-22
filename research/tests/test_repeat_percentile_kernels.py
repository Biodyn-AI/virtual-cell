import numpy as np
import pytest

from scripts.repeat_percentile_kernels import effects, smooth, fit, predict
from scripts.repeat_percentile_affine import weights, combine


def test_smoothing_matches_an_intercept_and_dense_system():
    rng = np.random.default_rng(216)
    z = rng.normal(size=(135, 6))
    k = z @ z[:128].T
    rhs = rng.normal(size=(128, 6))
    system = np.block([[k[:128]+2*np.eye(128), np.ones((128, 1))],
                       [np.ones((1, 128)), np.zeros((1, 1))]])
    coef = np.linalg.solve(system, np.vstack([rhs, np.zeros(6)]))
    direct = np.column_stack((k[128:], np.ones(7))) @ coef
    np.testing.assert_allclose(smooth(k, rhs, 2.), direct-direct.mean(0), atol=1e-12)


def test_reference_order_and_hidden_marker_order_do_not_matter():
    rng = np.random.default_rng(184)
    ref = rng.integers(10, size=(128, 6))
    query = rng.integers(10, size=(14, 6))
    y = rng.integers(10, size=ref.shape)
    p, c = rng.random((2, 142, 6))
    base = effects(ref, query, y, p, c)
    order = rng.permutation(128)
    both = np.r_[order, np.arange(128, 142)]
    new = effects(ref[order], query, y[order, ::-1], p[both, ::-1], c[both, ::-1])
    assert base.shape == (36, 14, 6)
    np.testing.assert_allclose(new, base[:, :, ::-1], atol=1e-12)
    np.testing.assert_allclose(new.mean(1), 0., atol=1e-12)
    with pytest.raises(ValueError):
        effects(ref, query, y, p[:128], c)


def test_unaugmented_fit_recovers_the_isolated_estimate():
    rng = np.random.default_rng(127)
    p = rng.random((40, 13, 6))
    v = rng.random((36, 13, 6))
    y = rng.random((13, 6))
    matrix = np.concatenate((p-y, v)).reshape(76, -1)
    g = matrix @ matrix.T / y.size
    expected = combine(p, weights(g[:40, :40], p, 0, anchor=0.))
    np.testing.assert_allclose(predict(p, v, fit(g, active=())), expected, atol=1.e-10)
    with pytest.raises(ValueError):
        fit(g, active=(0, 0))
