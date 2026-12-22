"""Study 578. Soft dose-order correction of five held viability estimates."""
from itertools import product

import numpy as np


GRID = np.array(list(product((1/32, 1/8, .5, 2., 8.), (.25, 1., 4., 16.))))
CORNERS = [0, 2, 6, 8]
HIDDEN = [1, 3, 4, 5, 7]
_INDICES = np.arange(9).reshape(3, 3)
_EDGES = np.diff(np.eye(9)[np.vstack((_INDICES, _INDICES.T))], axis=1).reshape(12, 9)


def starts(components, flags):
    """Combine the two fixed recipes, keeping unbounded values through the solve."""
    h = np.asarray(flags, dtype=float)[:, None]
    if (components.shape != (4, len(h), 5) or h.ndim != 2 or not np.isin(h, [0., .5, 1.]).all()
            or not np.isfinite(components).all()):
        raise ValueError('Require four complete estimates and one reporting flag per row')
    low_public, low_rank, high_public, high_near = components
    low = .75*low_public+.25*low_rank
    high = .75*high_public+.25*high_near
    return dict(order=(1.-h)*low+h*high, average=.5*(low+high), opposite=h*low+(1.-h)*high,
                public=(1.-h)*low_public+h*high_public, other=(1.-h)*low_rank+h*high_near)


def solve(start, corners, parameters, *, reverse=False):
    """Return all nine levels and a stationarity certificate for each row.

    Positive weights make this quadratic plus squared hinges strongly convex.
    Choose zero curvature at a hinge, and damp steps crossing active regions.
    """
    strength, rho = parameters
    n = len(start)
    if (np.shape(start) != (n, 5) or np.shape(corners) != (n, 4) or n == 0
            or not np.isfinite(start).all() or not np.isfinite(corners).all()
            or not np.isfinite(parameters).all() or strength < 0. or rho <= 0.):
        raise ValueError('Require finite components, nonnegative penalty and positive corner weight')
    base = np.empty((n, 9))
    base[:, HIDDEN] = start
    base[:, CORNERS] = corners
    weight = np.ones(9)
    weight[CORNERS] = rho
    edge = -_EDGES if reverse else _EDGES
    levels = base.copy()
    norm = np.zeros(n)

    def cost(idx, value):
        diff = value-base[idx]
        violation = np.maximum(value @ edge.T, 0.)
        return .5*((diff*diff) @ weight+strength*(violation*violation).sum(1))

    active = np.arange(n)
    for _ in range(60):
        excess = np.maximum(levels[active] @ edge.T, 0.)
        grad = weight*(levels[active]-base[active])+strength*(excess @ edge)
        norm[active] = np.linalg.norm(grad, axis=1)
        if not np.isfinite(norm).all():
            raise ArithmeticError('Nonfinite gradient')
        pending = norm[active] > 1.e-7
        active = active[pending]
        if not len(active):
            return levels, norm
        selected = (excess[pending] > 0.)[:, :, None]
        matrix = np.diag(weight)+strength*(edge.T @ (selected*edge))
        step = np.linalg.solve(matrix, -grad[pending, :, None])[:, :, 0]
        expected = (grad[pending]*step).sum(1)
        before = cost(active, levels[active])
        retry = np.arange(len(active))
        for _ in range(48):
            idx = active[retry]
            trial = levels[idx]+step[retry]
            rounding = 32.*np.finfo(float).eps*np.maximum(1., before[retry])
            accept = cost(idx, trial) <= before[retry]+1.e-4*expected[retry]+rounding
            levels[idx[accept]] = trial[accept]
            retry = retry[~accept]
            if not len(retry):
                break
            step[retry] *= .5
            expected[retry] *= .5
        else:
            raise ArithmeticError('Order correction line search failed')
    raise ArithmeticError('Order correction exceeded gradient tolerance')


def report(levels, flags):
    """Bound after the correction, using the original screen convention."""
    return np.clip(levels[:, HIDDEN], 0., np.where(np.asarray(flags)[:, None] == 0., 100., np.inf))


def calibrate(losses, pairs, flags):
    """Use only the training roster's cross-fitted validation errors."""
    flags = np.asarray(flags)
    pairs = np.asarray(pairs)
    if (set(flags) != {0., 1.} or losses.shape != (len(flags), len(GRID))
            or pairs.shape != flags.shape or not np.isfinite(losses).all()):
        raise ValueError('Require complete out-of-fold training losses in both reporting groups')

    def collapse(mask):
        return np.stack([losses[mask & (pairs == k)].mean(0) for k in np.unique(pairs[mask])])

    def rule(risk):
        weights = np.exp(-(risk-risk.min())/.03)
        return np.exp(np.average(np.log(GRID), weights=weights, axis=0))

    group = [collapse(flags == h).mean(0) for h in (0., 1.)]
    return dict(shared=rule(np.mean(group, axis=0)), rows=rule(losses.mean(0)),
                pairs=rule(collapse(np.ones(len(flags), dtype=bool)).mean(0)))
