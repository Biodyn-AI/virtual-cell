import numpy as np
from repeat_turnover_treated_mixture import (
    conditional_moments,
    fit_mixture,
    predict_mixture,
)


def test_conditional_gaussian_agrees_with_analytic_measurement_error_solution():
    mu = np.array([0.0, 0.0])
    cov = np.array([[1.0, 0.8], [0.8, 1.0]])
    x = np.array([[1.0], [1.0]])
    d = np.array([[0.0], [3.0]])
    means, vars_, _ = conditional_moments(x, d, mu, cov)
    np.testing.assert_allclose(means[:, 1], [0.8, 0.2])
    np.testing.assert_allclose(vars_[:, 1, 1], [0.36, 0.84])
    assert np.isfinite(vars_).all()
    model = [(1.0, mu, cov)]
    median, average = predict_mixture(model, x, d)
    np.testing.assert_allclose(median, [0.8, 0.2], atol=1e-8)
    np.testing.assert_allclose(average, [0.8, 0.2])


def test_single_gaussian_with_zero_errors_recovers_normal_linear_relationship():
    rng = np.random.default_rng(42)
    x = rng.normal(size=300)
    z = np.c_[x, 0.8 * x + rng.normal(0, 0.15, 300)]
    model = fit_mixture(z, np.zeros_like(z), 1)
    mean = predict_mixture(model, np.array([[1.0], [-1.0]]), np.zeros((2, 1)))[1]
    np.testing.assert_allclose(mean, [0.8, -0.8], atol=0.04)
