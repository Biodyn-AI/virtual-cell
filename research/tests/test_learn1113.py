import numpy as np
import pytest

from scripts.learn1113 import conditional, normalize, combine, correlation_prior


def test_explicit_feature_deletions():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 8))
    cov = a.T @ a + np.eye(8)
    q = rng.normal(size=(4, 5))
    q[:, 1] = np.nan
    check, forecast = conditional(cov, q)
    visible = np.array([0, 2, 3, 4])
    for i, index in enumerate(visible):
        use = visible[visible != index]
        naive = q[:, use] @ np.linalg.solve(cov[np.ix_(use, use)], cov[use, index])
        np.testing.assert_allclose(check[:, i], naive)
    np.testing.assert_allclose(forecast, q[:, visible] @ np.linalg.solve(
        cov[np.ix_(visible, visible)], cov[visible, 5:]))
    q[2, 0] = np.nan
    with pytest.raises(ValueError):
        conditional(cov, q)


def test_normalization_reference_excludes_panel_and_preserves_missing():
    values = np.array([[1., 2., 100.], [2., 1., 100.], [1., 4., 200.]])
    genes = ['a', 'b', 'c']
    expected = normalize(values, genes, ['a', 'b', 'd'], [0, 0, 1])
    assert np.isnan(expected[:, 2]).all()
    np.testing.assert_allclose(expected[0, 0], np.log2(101) - np.log2(151))
    np.testing.assert_allclose(expected[2, :2], 0.)
    values[0, 1] = 1234.
    np.testing.assert_allclose(normalize(values, genes, ['a', 'b', 'd'], [0, 0, 1])[:, 0], expected[:, 0])
    with pytest.raises(ValueError):
        normalize(values, genes, genes, [0, 0, 1])


def test_rowwise_calibration_is_independent_and_finite():
    rng = np.random.default_rng(23)
    v = rng.normal(size=(3, 10))
    z = rng.normal(size=(3, 8))
    v[2] = 0.
    weights = np.array([0.3, 0.7])
    visible = np.stack([v, -v], axis=-1)
    target = np.stack([z, -z], axis=-1)
    full = combine(visible, target, v, weights, 0.01)
    assert np.isfinite(full).all()
    np.testing.assert_allclose(full[0], z[0], atol=0.03)
    for i in range(len(v)):
        solo = combine(visible[[i]], target[[i]], v[[i]], weights, 0.01)
        np.testing.assert_allclose(solo[0], full[i])


def test_covariance_can_ignore_missing_genes():
    x = np.array([[np.nan, 3., 4.], [np.nan, -1., -2.]])
    c = correlation_prior(x)
    assert np.isfinite(c).all() and c[0, 0] == 0
    np.testing.assert_allclose(c, correlation_prior(3*x))
    assert np.linalg.eigvalsh(c).min() >= -1e-10
