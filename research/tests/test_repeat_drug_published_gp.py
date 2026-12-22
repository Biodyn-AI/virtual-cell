import numpy as np
from scipy.integrate import quad
from scipy.optimize._numdiff import approx_derivative
from scipy.special import betainc, ndtr
from scipy.stats import norm

from repeat_drug_published_gp import fit_latent, objective_inputs, variational_loss, observation_quantiles


def test_variational_gradient_with_outliers_and_nonzero_covariance():
    dose = [-3.1, -2.72, -2.3, -1.99, -1.75]
    task = objective_inputs(dose, [1.12, .87, .04, -.12])
    theta = np.linspace(-.19, .23, 20)
    value, grad = variational_loss(theta, *task[:3])
    numeric = approx_derivative(lambda v: variational_loss(v, *task[:3])[0], theta)
    assert np.isfinite(value)
    np.testing.assert_allclose(grad, numeric, atol=4e-7, rtol=2e-7)


def test_posterior_quantiles_match_observation_mixture_by_adaptive_integration():
    levels = np.array([.05, .25, .50, .75, .95])
    mean, variance, loss, convergence = fit_latent(np.arange(5), [1.30, .84, .32, .12])
    assert np.isfinite(loss) and convergence and variance > 0
    values = observation_quantiles(mean, variance, 80)
    for x, level in zip(values, levels):
        def integrand(z):
            prob = .001 + .998 * ndtr(mean + np.sqrt(variance) * z)
            return norm.pdf(z) * (.999 * betainc(50*prob, 50*(1-prob), x) + .001*x**10)
        value = quad(integrand, -10., 10., epsabs=1e-10)[0]
        np.testing.assert_allclose(value, level, atol=3e-8)
