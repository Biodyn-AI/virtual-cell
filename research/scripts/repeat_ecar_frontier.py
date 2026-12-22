"""Bounds on the best common mixture under absolute error in two ECAR studies."""
from collections import Counter
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning


def scenarios(blocks, groups, residual):
    """Equal blocks, equal plate-cultures in a block and equal wells in a group."""
    units = sorted(set(blocks))
    if len(units) < 2 or len(groups) != len(blocks) or len(residual) != len(blocks):
        raise ValueError('Require at least two blocks and aligned group identifiers')
    counts = Counter(zip(blocks, groups, strict=True))
    per_block = Counter(k for k, _ in counts)
    mass = np.zeros((len(units), len(blocks)))
    for i, (k, g) in enumerate(zip(blocks, groups, strict=True)):
        mass[units.index(k), i] = 1/(counts[k, g]*per_block[k])
    weights = np.vstack([mass.mean(0), (mass.sum(0)-mass)/(len(units)-1)])
    return weights, (weights @ abs(residual)).min(1)


def _simplex(values):
    positive = np.maximum(0., values)
    if not np.isfinite(positive).all() or positive.sum() == 0:
        raise ValueError('Cannot normalize a zero or nonfinite vector')
    return positive/positive.sum()


def bounds(residual, normalized, weights, allocation, signed):
    """Bound the ratio without trusting an optimizer's objective or feasibility flags."""
    # A weighted average over scenarios is a lower bound on their maximum.
    # Its per-well costs times |error| dominate the signed linear objective.
    cap = _simplex(allocation) @ normalized
    linear = np.clip(signed, -cap, cap)
    lower = max(0., float((linear @ residual).min()))
    upper = float((normalized @ abs(residual @ _simplex(weights))).max())
    return lower, upper


def solve(residual, normalized):
    """Minimize the worst ratio by mixing predictions before taking the absolute value."""
    n, m = residual.shape
    k = len(normalized)
    if (not n or not m or not k or normalized.shape != (k, n)
            or not np.isfinite(residual).all() or not np.isfinite(normalized).all()
            or normalized.min() < 0 or normalized.sum(1).min() <= 0):
        raise ValueError('Require finite residuals and nonnegative scenario costs')
    # Columns are method weights, per-well absolute errors, and the maximum ratio.
    x = sparse.csr_matrix(residual)
    identity = sparse.eye(n)
    upper = sparse.bmat([[x, -identity, None], [-x, -identity, None],
                         [None, sparse.csr_matrix(normalized), -np.ones((k, 1))]], format='csr')
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS-specific thread limit.
        warnings.filterwarnings('ignore', 'Unrecognized options detected.*threads', OptimizeWarning)
        lp = linprog(np.r_[np.zeros(m+n), 1.], A_ub=upper, b_ub=np.zeros(2*n+k),
                     A_eq=np.r_[np.ones(m), np.zeros(n+1)][None], b_eq=[1.], method='highs-ipm',
                     options=dict(threads=1, primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9, ipm_optimality_tolerance=1.e-9))
    if not lp.success:
        raise ArithmeticError(lp.message)
    w = _simplex(lp.x[:m])
    dual = -lp.ineqlin.marginals
    allocations = _simplex(dual[2*n:])
    signed = dual[:n]-dual[n:2*n]
    lower, upper = bounds(residual, normalized, w, allocations, signed)
    if abs(lower-upper) > 1.e-7 or abs(upper-lp.fun) > 1.e-7:
        raise ArithmeticError('Unresolved minimax ratio')
    return dict(weights=w, allocation=allocations, signed=signed, ratio=(lower, upper))
