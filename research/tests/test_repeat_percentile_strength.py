import numpy as np

from scripts.repeat_percentile_residual import update
from scripts.repeat_percentile_strength import predict, score


def test_projected_fit_matches_direct_intercept_identity():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(28, 8))
    r = rng.normal(size=28)
    v = x @ x.T + np.eye(28)
    iv = np.linalg.inv(v)
    shift = (iv @ r).sum()/iv.sum()
    scale = ((r-shift) @ iv @ (r-shift))/27
    logdet = np.linalg.slogdet(v)[1] + np.log(iv.sum()/28)
    expected = -.5*(logdet + 27*np.log(scale))
    np.testing.assert_allclose(score(r, v), expected, atol=1e-12)
    np.testing.assert_allclose(score(r+10, v*10), expected, atol=1e-12)


def sample():
    rng = np.random.default_rng(42)
    x, y = rng.integers(10, size=(2, 128, 6))
    query = rng.integers(10, size=(37, 6))
    direct, count = rng.uniform(.25, .75, size=(2, 165, 6))
    return x, y, query, direct, count


def test_original_component_and_weighted_average_match_direct_calculation():
    args = sample()
    forecasts, scores, weights = predict(*args)
    assert scores.shape == (6, 6)
    np.testing.assert_allclose(forecasts['factor_1'], update(*args)['residual'], atol=1e-12)
    for j in range(6):
        w = np.exp(.5*(scores[j]+scores.mean(0)))
        w /= w.sum()
        np.testing.assert_allclose(weights[j], w, atol=1e-12)
        levels = np.stack([forecasts['factor_'+str(k)][:,j] for k in (0,1,4,16,64,256)])
        np.testing.assert_allclose(w @ levels, forecasts['strength'][:,j], atol=1e-12)


def test_reference_reordering_and_constant_values():
    x,y,q,d,p = sample()
    values, _, _ = predict(x,y,q,d,p)
    order = np.r_[127:-1:-1, 128:165]
    again, _, _ = predict(x[::-1], y[::-1], q, d[order], p[order])
    constant, _, _ = predict(0*x,0*y,0*q,0*d+.5,0*p+.5)
    for key in values:
        np.testing.assert_allclose(values[key], again[key], atol=1e-12)
        np.testing.assert_allclose(constant[key], .5, atol=1e-12)


def test_changing_only_queries_cannot_change_fit_criterion():
    x, y, query, d, p = sample()
    _, scores, weights = predict(x, y, query, d, p)
    d[128:] = 1-d[128:]
    p[128:] = 1-p[128:]
    _, second, fit = predict(x, y, query*10, d, p)
    np.testing.assert_allclose(scores, second, atol=1e-12)
    np.testing.assert_allclose(weights, fit, atol=1e-12)
