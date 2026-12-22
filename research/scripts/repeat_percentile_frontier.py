"""Worst-site error ratio attainable by a shared convex mixture of methods."""

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize


def _simplex(weights):
    positive = np.maximum(weights, 0.)
    return positive / positive.sum(axis=-1, keepdims=True)


def _fit(q, scale):
    sites, blocks, methods, _ = q.shape
    # Subtract a constant on each simplex to resolve small differences between
    # methods that share nearly all of their residual variance.
    center = q.mean(axis=(-1, -2))
    offset = (center.sum(1) - center.sum(1).max()) / scale
    matrix = (q - center[:, :, None, None]) / scale
    initial = np.r_[np.full(blocks*methods, 1/methods), 0.]
    sums = np.repeat(np.eye(blocks), methods, axis=1)
    equalities = np.column_stack((sums, np.zeros(blocks)))

    def surface(x):
        return np.einsum("sbij,bj->sbi", matrix, x[:-1].reshape(blocks, methods)).reshape(sites, -1)

    # The last coordinate bounds every site's scaled loss from above.
    constraints = [
        dict(type="eq", fun=lambda x: equalities @ x - 1., jac=lambda x: equalities),
        dict(type="ineq", fun=lambda x: x[-1] - offset - surface(x) @ x[:-1],
             jac=lambda x: np.column_stack((-2*surface(x), np.ones(sites)))),
    ]
    fit = minimize(lambda x: x[-1], initial, jac=lambda x: np.r_[np.zeros(len(x)-1), 1.],
                   constraints=constraints, bounds=[(0., 1.)]*(len(initial)-1) + [(None, None)],
                   method="SLSQP", options=dict(ftol=1e-13, maxiter=500))
    # Judge convergence by the certified gap below, independent of solver status.
    return _simplex(fit.x[:-1].reshape(blocks, methods))


def _certificate(q, weights, scale):
    sites, blocks, methods, _ = q.shape
    slopes = 2*np.einsum("sbij,bj->sbi", q, weights)
    values = (slopes * weights).sum(axis=2)
    ratios = values.sum(1) / 2
    # For any site distribution, a weighted tangent bounds worst-site error
    # from below. The LP maximizes its minimum on each simplex over that
    # distribution, with one auxiliary lower bound per block of methods.
    changes = (slopes - values[:, :, None]) / scale
    constraints = np.column_stack((-changes.reshape(sites, -1).T,
                                   np.repeat(np.eye(blocks), methods, axis=0)))
    # HiGHS shares its scheduler across calls. Match the acidification solver's
    # single worker even when the rank calculation runs first in the process.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options detected.*threads', OptimizeWarning)
        program = linprog(np.r_[(ratios.max()-ratios)/scale, -np.ones(blocks)],
                          A_ub=constraints, b_ub=np.zeros(blocks*methods),
                          A_eq=[np.r_[np.ones(sites), np.zeros(blocks)]], b_eq=[1.],
                          bounds=[(0., 1.)]*sites + [(None, None)]*blocks, method="highs",
                          options={"threads": 1})
    if not program.success:
        raise ArithmeticError(program.message)
    dual = _simplex(program.x[:sites])
    # Recompute the certificate from feasible weights without trusting LP slacks.
    gradient = np.einsum("s,sbm->bm", dual, slopes)
    lower = float(gradient.min(1).sum() - dual @ ratios)
    upper = float(ratios.max())
    if not -1e-11 <= upper - lower < 1e-5:
        raise ArithmeticError(f"Unresolved mixture bounds {lower} to {upper}")
    return dict(weights=np.broadcast_to(weights, (6, methods)).copy(), ratios=ratios,
                dual=dual, lower=min(lower, upper), upper=upper)


def frontier(gram, baseline, *, by_marker=False):
    """Bound the minimum worst-site ratio of mean marker MSE to baseline."""
    g, b = np.asarray(gram, dtype=float), np.asarray(baseline, dtype=float)
    if (g.ndim != 4 or not g.size or g.shape[1] != 6 or g.shape[2] != g.shape[3]
            or b.shape != (len(g),) or not np.isfinite(b).all() or b.min() <= 0
            or not np.isfinite(g).all() or not np.allclose(g, g.swapaxes(-1, -2), atol=1e-12, rtol=1e-12)):
        raise ValueError("Require symmetric marker Gram matrices and positive site baselines")
    q = (g + g.swapaxes(-1, -2)) / (2*b[:, None, None, None])
    if np.linalg.eigvalsh(q).min() < -1e-10:
        raise ValueError("A nonconvex Gram matrix invalidates the certificate")
    q = q/6 if by_marker else q.mean(axis=1, keepdims=True)
    scale = max(float(np.ptp(q, axis=(-1, -2)).max()), 1e-8)
    return _certificate(q, _fit(q, scale), scale)
