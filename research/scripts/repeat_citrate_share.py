"""Fit the singly labeled share of labeled acetyl with the precursor model fixed."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from scripts.repeat_citrate_condensation import _check_features, predict_citrate


def design(x):
    """Lactate-derived and malate M+1/M+2 log ratios, then the M+0 difference."""
    x = np.asarray(x, dtype=float)
    _check_features(x)
    single = 2 * (x[:, 1] + x[:, 2]) / 3
    double = x[:, 3] + x[:, 2] / 3
    return np.column_stack([np.log((single + .0001) / (double + .0001)),
                            np.log((x[:, 5] + .0001) / (x[:, 6] + .0001)),
                            x[:, 4] - x[:, 9]])


def endpoints(fit, x):
    """Two spectra per specimen with all labeled acetyl in M+2 or M+1 respectively."""
    x = np.asarray(x, dtype=float)
    zero = predict_citrate(fit, x, shape_prior=2., share_prior=.75, acetyl_from_lactate=0.)
    # Lactate enters the frozen convolution only through the single/double ratio.
    # This basis vector makes that ratio all single, including for unlabeled samples.
    basis = x.copy()
    basis[:, :4] = [0., 1., 0., 0.]
    one = predict_citrate(fit, basis, shape_prior=2., share_prior=.75, acetyl_from_lactate=1.)
    return np.stack((zero, one), axis=1)


def _loss(theta, z, residual, delta, weight, penalty):
    share = expit(z @ theta)
    error = residual + share[:, None] * delta
    distance = np.sqrt(error**2 + 1e-10)
    loss = .5 * weight @ distance.sum(axis=1) + penalty * (theta[1:]**2).sum()
    derivative = .5 * weight * (delta * error / distance).sum(axis=1)
    grad = z.T @ (derivative * share * (1 - share))
    grad[1:] += 2 * penalty * theta[1:]
    return float(loss), grad


def estimate(z, endpoints, y, donors, held, penalty, *, mode="full"):
    """Fit on complete training donors only. Return held spectra and their shares."""
    widths = {"constant": 0, "lactate": 1, "full": 3}
    if mode not in widths or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid acetyl model or penalty")
    z, endpoints = np.asarray(z, dtype=float), np.asarray(endpoints, dtype=float)
    donors, held = np.asarray(donors), np.asarray(held)
    n = len(donors)
    if (donors.shape != (n,) or held.shape != (n,) or held.dtype.kind != "b"
            or not held.any() or held.all() or np.intersect1d(donors[held], donors[~held]).size
            or z.shape != (n, 3) or endpoints.shape != (n, 2, 7) or np.shape(y) != (n, 7)):
        raise ValueError("Expected matched spectra with separate training and held donors")
    train = ~held
    truth = np.asarray(y)[train]
    features = z[:, :widths[mode]]
    if (not np.isfinite(features).all() or not np.isfinite(endpoints).all()
            or not np.isfinite(truth).all()
            or not np.array_equal(endpoints[:, 0, 0], endpoints[:, 1, 0])
            or not np.array_equal(endpoints[train, 0, 0], truth[:, 0])):
        raise ValueError("Expected finite spectra and matching observed citrate M+0")

    _, index, counts = np.unique(donors[train], return_inverse=True, return_counts=True)
    weight = 1. / (len(counts) * counts[index])
    zero = endpoints[:, 0]
    delta = endpoints[:, 1] - zero
    residual = zero[train] - truth
    change = delta[train]
    if mode == "constant":
        def distance(fraction):
            return .5 * weight @ np.sqrt((residual + fraction * change)**2 + 1e-10).sum(1)

        fit = minimize_scalar(distance, bounds=(0., 1.), method="bounded",
                              options={"xatol": 1e-12})
        if not fit.success:
            raise RuntimeError(fit.message)
        share = np.full(held.sum(), min((fit.x, 0., 1.), key=distance))
    else:
        centered = features - weight @ features[train]
        scale = np.sqrt(weight @ (centered[train]**2))
        standardized = centered / np.where(scale > 1e-12, scale, 1.)
        model = np.column_stack([np.ones(n), standardized])
        fit = minimize(_loss, np.zeros(model.shape[1]), method="L-BFGS-B", jac=True,
                       args=(model[train], residual, change, weight, penalty),
                       options={"maxiter": 500, "maxls": 60, "ftol": 1e-14, "gtol": 1e-11})
        if not fit.success:
            raise RuntimeError(fit.message)
        share = expit(model[held] @ fit.x)
    return zero[held] + share[:, None] * delta[held], share
