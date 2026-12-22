"""Numerical implementation of the published responder GP and its predictive observation quantiles.

The kernel, white variational parameterization, 20-point likelihood quadrature,
and clipped beta density follow Wang et al. (eLife 60352) and GPflow 1.5.1.
"""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import betaln, betainc, digamma, expit, ndtr


NODES, WEIGHTS = np.polynomial.hermite.hermgauss(20)
NODES = np.sqrt(2) * NODES
WEIGHTS = WEIGHTS / np.sqrt(np.pi)
TRI = np.tril_indices(5)
DIAG = TRI[0] == TRI[1]
LEVELS = (.05, .25, .50, .75, .95)


def _kernel(x, y):
    distance = np.sqrt(3) * abs(x[:, None] - y) / .3
    return .2 * (1 + distance) * np.exp(-distance) + .1 * x[:, None] * y


def objective_inputs(logdose, neighbors):
    """Prepare four observed concentrations and the authors' virtual no-drug control."""
    x = np.asarray(logdose, float)
    y = np.asarray(neighbors, float)
    if (x.shape != (5,) or y.shape != (4,) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.any(np.diff(x) <= 0)):
        raise ValueError("Expected five increasing log concentrations and four finite viabilities")
    x = .2 + .8 * (x - x[0]) / (x[-1] - x[0])
    target = x[2:3]
    x = x[[0, 1, 3, 4]]
    control = x.min() - np.mean(np.diff(x))
    x = np.r_[control, x]
    y = np.clip(np.r_[1., y], 1e-6, 1-1e-6)
    chol = np.linalg.cholesky(_kernel(x, x) + 1e-6 * np.eye(5))
    projection = np.linalg.solve(chol, _kernel(x, target)).ravel()
    conditional_var = _kernel(target, target)[0, 0] - projection @ projection
    return chol, np.log(y)[:, None], np.log1p(-y)[:, None], projection, conditional_var


def _factor(parameters):
    lower = np.zeros((5, 5))
    lower[TRI] = parameters
    lower[np.diag_indices(5)] = np.exp(parameters[DIAG])
    return lower


def variational_loss(theta, chol, log_y, log_rest):
    """Negative evidence lower bound and analytic gradient in whitened coordinates."""
    mean = theta[:5]
    factor = _factor(theta[5:])
    scaled = chol @ factor
    sd = np.linalg.norm(scaled, axis=1)
    latent = (chol @ mean)[:, None] + sd[:, None] * NODES
    prob = .001 + .998 * ndtr(latent)
    alpha, beta = 50 * prob, 50 * (1 - prob)
    lp = (alpha-1)*log_y + (beta-1)*log_rest - betaln(alpha, beta)
    outlier = np.log(.001 * 10) + 9 * log_y
    ordinary = np.log(.999) + lp
    mixture = np.logaddexp(outlier, ordinary)
    responsibility = expit(ordinary - outlier)
    # GPflow's switched likelihood uses plain beta noise at the virtual control.
    mixture[0] = lp[0]
    responsibility[0] = 1.
    slope = 50 * (log_y - log_rest - digamma(alpha) + digamma(beta))
    slope *= .998 / np.sqrt(2*np.pi) * np.exp(-.5 * latent**2) * responsibility
    kl = .5 * (mean @ mean + (factor**2).sum() - 5) - theta[5:][DIAG].sum()
    grad_mean = mean - chol.T @ (slope @ WEIGHTS)
    grad_sd = slope @ (WEIGHTS * NODES)
    grad_factor = (factor - chol.T @ ((grad_sd/sd)[:, None] * scaled))[TRI]
    grad_factor[DIAG] = grad_factor[DIAG] * np.diag(factor) - 1
    return kl - np.sum(mixture @ WEIGHTS), np.r_[grad_mean, grad_factor]


def fit_latent(logdose, neighbors):
    chol, log_y, log_rest, projection, conditional_var = objective_inputs(logdose, neighbors)
    opt = minimize(variational_loss, np.zeros(20), args=(chol, log_y, log_rest),
                   method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "gtol": 2e-6, "maxiter": 300})
    mean = projection @ opt.x[:5]
    variance = conditional_var + np.sum((projection @ _factor(opt.x[5:]))**2)
    if not np.isfinite([mean, variance, opt.fun]).all() or variance <= 0:
        raise ValueError("Invalid variational fit")
    return float(mean), float(variance), float(opt.fun), bool(opt.success)


def observation_quantiles(mean, variance, points=80):
    """Integrate experimental beta noise and the outlier component over the latent GP."""
    nodes, weights = np.polynomial.hermite.hermgauss(points)
    prob = .001 + .998 * ndtr(mean + np.sqrt(2 * variance) * nodes)
    alpha, beta = 50 * prob, 50 * (1-prob)
    weights = .999 * weights / np.sqrt(np.pi)
    def cdf(x):
        return weights @ betainc(alpha, beta, x) + .001 * x**10
    return np.array([brentq(lambda x: cdf(x)-level, 0., 1., xtol=2e-14) for level in LEVELS])
