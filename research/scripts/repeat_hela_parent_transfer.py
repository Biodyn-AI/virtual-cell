"""Transfer a paired wild-type measurement and combine out-of-fold RNA forecasts."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def parent_transfer(altered, wild, observed_wild, coverage, altered_initial, wild_initial,
                    background, prior_bases=200., amplitude=True):
    """Borrow the wild-type error relative to its own gene-specific kinetic expectation."""
    altered, wild, observed, depth, alt0, wt0 = np.broadcast_arrays(
        *map(lambda x: np.asarray(x, dtype=float),
             (altered, wild, observed_wild, coverage, altered_initial, wild_initial)))
    if prior_bases < 0 or np.any(depth < 0) or not np.isfinite(depth).all():
        raise ValueError("Coverage and prior base counts must be nonnegative and finite")
    if np.any((depth > 0) != np.isfinite(observed)):
        raise ValueError("A wild-type observation needs positive coverage")
    if not all(np.isfinite(v).all() for v in (altered, wild, alt0, wt0)):
        raise ValueError("Missing physical expectation or baseline")
    ratio = np.clip((alt0 - background) / np.maximum(wt0 - background, .0001), .5, 2.) if amplitude else 1.
    precision = np.divide(depth, depth+prior_bases, out=np.zeros_like(depth), where=depth>0)
    return np.clip(altered + precision * ratio * np.nan_to_num(observed - wild), 0., 1.)


def stacking_weights(forecasts, observed, penalty=.02):
    """Minimize out-of-fold MAE plus the specified quadratic distance from equal weights."""
    x = np.asarray(forecasts, dtype=float)
    y = np.asarray(observed, dtype=float)
    if x.ndim != 2 or not x.size or y.shape != (len(x),) or penalty<0:
        raise ValueError("Expected out-of-fold forecasts for the same nonempty cohort")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite calibration value")
    n, m = x.shape
    member_loss = abs(x-y[:,None]).mean(axis=0)
    if member_loss.min() == 0:
        exact = member_loss == 0
        return exact / exact.sum()
    # One nonnegative auxiliary error per gene gives an exact linear objective
    # for absolute loss. Successive tangent bounds certify the quadratic term.
    scaling = member_loss.min()
    delta = (x-y[:,None])/scaling
    identity = sparse.eye(n, format="csr")
    zeros = sparse.csr_matrix((n,1))
    constraints = sparse.vstack([sparse.hstack([sign*delta,-identity,zeros]) for sign in (-1,1)], format="csr")
    bounds = np.zeros(2*n)
    objective = np.r_[np.zeros(m),np.full(n,1/n),1.]
    simplex = sparse.csr_matrix(np.r_[np.ones(m),np.zeros(n+1)][None])
    center = np.full(m,1/m)
    for _ in range(100):
        solved = linprog(objective,A_ub=constraints,b_ub=bounds,A_eq=simplex,b_eq=[1.],method="highs")
        if not solved.success:
            raise RuntimeError(solved.message)
        w = solved.x[:m]
        quadratic = penalty * np.sum((w-center)**2)
        if quadratic - solved.x[-1] < 1e-8:
            return w
        slope = 2*penalty*(w-center)
        tangent = sparse.csr_matrix(np.r_[slope,np.zeros(n),-1.][None])
        constraints = sparse.vstack([constraints,tangent],format="csr")
        bounds = np.r_[bounds,slope@w - quadratic]
    raise ArithmeticError("Could not certify stacking weights within tolerance")
