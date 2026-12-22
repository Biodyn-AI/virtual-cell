"""Fit combinations of predictive distributions with donor-balanced log-count CRPS."""
import numpy as np
from scipy.optimize import isotonic_regression, minimize

from scripts.repeat_surface_score import GRID, WIDTHS

INPUTS = ("kumo", "multi", "joint", "binding", "mixture", "capture", "unified", "shift",
          "weighted3411", "tabicl", "tabdpt", "transfer_tabicl", "transfer_tabdpt",
          "marginal", "extra_shared_2", "ridge_cdf_100", "ridge_normal_100")


def combine(cdf, weights):
    """Apply a common distribution mixture or a separately fitted one per marker."""
    if weights.ndim == 1:
        return np.einsum("m,mijk->ijk", weights, cdf)
    return np.einsum("jm,mijk->ijk", weights, cdf)


def error_gram(cdf, y):
    """Return one matrix per target. The quadratic form equals the score for affine weights."""
    target = y[..., None] <= GRID[:-1]
    blocks = []
    for k in range(y.shape[1]):
        difference = np.subtract(cdf[:, :, k], target[:, k], dtype=float)
        scaled = (difference * np.sqrt(WIDTHS)).reshape(len(cdf), -1)
        blocks.append(scaled @ scaled.T / len(y))
    return np.stack(blocks)


def simplex(gram):
    """Solve the constrained least-squares problem using only source donors."""
    n = len(gram)
    solution = minimize(lambda v: (v @ gram @ v, 2 * gram @ v), np.full(n, 1/n),
                        jac=True, method="SLSQP", bounds=[(0., 1.)]*n,
                        constraints={"type": "eq", "fun": lambda v: v.sum()-1,
                                     "jac": lambda v: np.ones_like(v)},
                        options={"ftol": 1.e-12, "maxiter": 1000})
    if not solution.success:
        raise ValueError(solution.message)
    return solution.x / solution.x.sum()


def project(forecast):
    """Return the closest valid CDF at each cell and marker in the score's own norm."""
    matrix = forecast.reshape(-1, len(WIDTHS)).astype(float, copy=True)
    for row in np.flatnonzero((np.diff(matrix) < 0).any(1)):
        matrix[row] = isotonic_regression(matrix[row], weights=WIDTHS).x
    return matrix.clip(0., 1.).reshape(forecast.shape)


def design(cdf, x):
    """Use only the original forecasts and observed backbone counts at prediction time."""
    base = (cdf["kumo"].astype(float) + cdf["multi"])/2
    # Two calibrated predictions can average away real variation across cells.
    # Estimate how much to restore using the receiving donor's unlabeled forecast pool.
    mean = base.mean(0)
    between = base-mean
    contrast = cdf["kumo"]-base
    uncertainty = base*(1-base)
    support = np.sqrt((np.square(contrast) @ WIDTHS)[...,None])
    spread = (uncertainty @ WIDTHS)[..., None]
    signal = ((between**2) @ WIDTHS).mean(0)[:,None]
    differences = np.log1p(x.astype(float))
    depth = np.median(differences-np.median(differences, axis=0), axis=1)
    depth = ((depth-depth.mean()) / max(depth.std(), .15)).clip(-3,3)[:, None, None]
    features = {
        "kumo": contrast,
        "centered": between,
        "location": uncertainty,
        "sharpness": uncertainty*(2*base-1),
        "depth": depth*uncertainty,
        "deviation": between*uncertainty,
        "asymmetry": contrast*(2*base-1),
        "confidence": contrast*uncertainty,
        "disagreement": contrast*support,
        "width": contrast*spread,
        "signal": contrast*signal,
        "shrink": between*support,
        "resolution": between*spread,
        "depth_contrast": contrast*depth,
        "depth_sharpness": depth*uncertainty*(2*base-1),
        "marginal_bias": cdf["marginal"]-mean,
        "disagreement_bias": np.broadcast_to(contrast.mean(0), base.shape),
    }
    for key in INPUTS[2:]:
        if key != "marginal" and key in cdf:
            features["delta_"+key] = cdf[key]-base
    return base, features


def moments(base, columns, observed):
    """A small per-donor cross-product suffices for ridge fitting and exact sample weighting."""
    residual = (observed[..., None] <= GRID[:-1])-base
    matrix = np.stack([*columns.values(), residual])
    matrix *= np.sqrt(WIDTHS)
    matrix = matrix.reshape(len(matrix), -1)
    return list(columns), matrix @ matrix.T / observed.size


def fit_residual(names, gram, penalty, subset=None):
    """Estimate a shared correction across all cells and proteins of the source donors."""
    idx = np.array([i for i, key in enumerate(names) if subset is None or key in subset])
    left = gram[np.ix_(idx, idx)] + penalty*np.eye(len(idx))
    coef = np.linalg.solve(left, gram[idx, -1])
    return {names[i]: float(v) for i, v in zip(idx, coef)}


def predict(cdf, x, weights):
    """Apply the specified residual correction to the whole query panel of one donor."""
    base, columns = design(cdf, x)
    values = base.copy()
    for key, coefficient in weights.items():
        values += coefficient*columns[key]
    return project(values)
