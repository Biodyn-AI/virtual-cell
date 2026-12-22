"""Learn a convex forecast from earlier, measured protein transitions in one cell model."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack


def fit_weights(components, observed):
    """Minimize absolute error with one slack variable per measured protein."""
    forecasts = np.asarray(components, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (forecasts.ndim != 2 or not forecasts.shape[1] or not len(forecasts)
            or observed.shape != (len(forecasts),) or not np.isfinite(observed).all()
            or not np.isfinite(forecasts).all()):
        raise ValueError('Expected a finite matrix of forecasts and one measured change per row')
    n, m = forecasts.shape
    # Positive and negative residuals are both bounded by the same nonnegative slack.
    design = csr_matrix(forecasts)
    slack = -eye(n, format='csr')
    constraints = vstack((hstack((design, slack)), hstack((-design, slack))), format='csr')
    objective = np.r_[np.zeros(m), np.ones(n)]
    simplex = csr_matrix(np.r_[np.ones(m), np.zeros(n)].reshape(1, -1))
    fit = linprog(objective, A_ub=constraints, b_ub=np.r_[observed, -observed],
                  A_eq=simplex, b_eq=[1.0], bounds=(0, None), method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:m]


def apply_weights(components, weights):
    weights = np.asarray(weights, dtype=float)
    components = np.asarray(components, dtype=float)
    if (components.ndim != 2 or weights.shape != (components.shape[1],)
            or not np.isfinite(components).all() or not np.isfinite(weights).all()
            or weights.min() < -1e-8 or abs(weights.sum() - 1) > 1e-8):
        raise ValueError('Expected finite component forecasts and nonnegative weights summing to one')
    return components @ weights

