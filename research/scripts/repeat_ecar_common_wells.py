"""Limits on a common distribution of measurement policies across laboratories."""
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def scenarios(active, common):
    """Rows for all blocks and each omission. Policy costs can change the best policy."""
    if (active.ndim != 2 or active.shape != common.shape or len(active) < 2
            or not np.isfinite(active).all() or not np.isfinite(common).all()):
        raise ValueError('Require matching finite policy losses on two or more blocks')

    def leave_out(cost):
        return np.vstack((cost.mean(0), (cost.sum(0)-cost)/(len(cost)-1)))

    actual = leave_out(active)
    return leave_out(common)-actual, actual.min(1, keepdims=True)-actual


def bound(payoff):
    """Maximize the worst expected gain. Return independently checkable simplex bounds."""
    if payoff.ndim != 2 or not payoff.size or not np.isfinite(payoff).all():
        raise ValueError('Require a finite scenario by policy matrix')
    m, n = payoff.shape
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options detected.*threads', OptimizeWarning)
        program = linprog(np.r_[np.zeros(n), -1.], A_ub=np.column_stack((-payoff, np.ones(m))),
                          b_ub=np.zeros(m), A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                          bounds=[(0., 1.)]*n + [(None, None)], options={'threads': 1})
    if not program.success:
        raise ArithmeticError(program.message)
    w = np.maximum(0., program.x[:-1])
    v = np.maximum(0., -program.ineqlin.marginals)
    w /= w.sum()
    v /= v.sum()
    lower, upper = float((payoff @ w).min()), float((v @ payoff).max())
    if not np.isfinite([lower, upper]).all() or not -1.e-10 <= upper-lower < 1.e-7:
        raise ArithmeticError('Unresolved design bound')
    return dict(probabilities=w.tolist(), dual=v.tolist(), lower=lower, upper=upper)
