"""Numerically enclose hindsight gains for common averages of issued well forecasts.

These functions are diagnostics on previously scored outcomes. Nothing learned
here is an estimator for a new screen.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def budget(draws):
    """Generous failure count consistent with a positive empirical 1.25% quantile."""
    if draws < 2:
        raise ValueError('At least two draws required')
    return int(np.ceil((draws-1)*.0125))


def _validate(error, groups, rows):
    error = np.asarray(error, float)
    groups = np.asarray(groups)
    rows = np.asarray(rows, float)
    if (error.ndim != 3 or min(error.shape) <= 0 or not np.isfinite(error).all()
            or groups.dtype.kind not in 'iu' or groups.shape != (error.shape[1],)
            or not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))
            or rows.ndim != 2 or not len(rows) or rows.shape[1] != len(error)
            or not np.isfinite(rows).all() or np.any(rows < 0.) or np.any(rows.sum(1) <= 0.)):
        raise ValueError('Need finite grid by well by method errors, contiguous classes and positive panel mass')
    return error, groups, rows


def necessary(error, groups, draw_weights, best):
    """Convert draw-wise competitor minima into two necessary mean inequalities.

    Each method bounds the excess loss for its own positions. For a successful
    average at most k draws may contribute positive excess. Jensen's inequality
    upper-bounds their sum by a mixture of component-specific worst k excesses.
    It is deliberately allowed that different components fail on different draws.
    """
    error, groups, draw_weights = _validate(error, groups, draw_weights)
    n = len(draw_weights)
    best = np.asarray(best, float)
    if best.shape != (n,) or not np.isfinite(best).all() or np.any(best <= 0.):
        raise ValueError('Need positive reselected errors')
    k = budget(n)
    rows = np.vstack([draw_weights.mean(0)/best.mean(), (1./best)@draw_weights/n])
    allowance = np.empty((2, groups.max()+1, error.shape[2]))
    for g in np.unique(groups):
        keep = groups==g
        partial = np.abs(error[:, keep]).sum(1)/len(groups)
        excess = draw_weights@partial
        excess -= keep.mean()*best[:, None]
        np.maximum(excess, 0., out=excess)
        for i, divisor in enumerate((best.mean(), best[:, None])):
            normalized = excess/divisor
            normalized.partition(n-k, axis=0)
            allowance[i, g] = normalized[-k:].sum(0)/n
    return rows, allowance


def bound(error, groups, rows, allowance=None):
    """Enclose the smallest worst normalized loss minus any allowable failure slack.

    error[i,p,m] is the signed error of method m at grid i and position p. Each
    row contains panel weights per grid divided by the best competitor's MAE.
    """
    error, groups, rows = _validate(error, groups, rows)
    n, positions, methods = error.shape
    classes = int(groups.max())+1
    shape = (len(rows), classes, methods)
    slack = np.zeros(shape) if allowance is None else np.asarray(allowance, float)
    if slack.shape != shape or not np.isfinite(slack).all() or np.any(slack < 0.):
        raise ValueError('Invalid failure allowance')

    # One row per active well. Keep the method columns sparse across classes.
    active = np.any(rows>0., axis=0)
    error, rows = error[active], rows[:, active]
    n = len(error)
    well_groups = np.tile(groups, n)
    E = error.reshape(-1, methods)
    size = len(E)
    columns = classes*methods
    ids = well_groups[:, None]*methods + np.arange(methods)
    design = sparse.csr_matrix((E.ravel(), ids.ravel(), np.arange(size+1)*methods),
                               shape=(size, columns))
    mass = np.repeat(rows/positions, positions, axis=1)
    # Unknowns are the class weights, wellwise absolute errors and worst ratio.
    identity = sparse.eye(size, format='csr')
    A = sparse.bmat([[design, -identity, None], [-design, -identity, None],
                     [-slack.reshape(len(rows), columns), mass, -np.ones((len(rows), 1))]],
                    format='csc')
    eq = sparse.kron(sparse.eye(classes), np.ones((1, methods)))
    simplex = sparse.hstack([eq, sparse.csr_matrix((classes, size+1))], format='csc')
    objective = np.zeros(A.shape[1])
    objective[-1] = 1.
    # Absolute-error auxiliaries are nonnegative. The corrected ratio may be negative.
    limits = [(0., None)]*(len(objective)-1)+[(None, None)]
    fit = linprog(objective, A_ub=A, b_ub=np.zeros(A.shape[0]), A_eq=simplex, b_eq=np.ones(classes),
                  bounds=limits, method='highs-ds', options={'dual_feasibility_tolerance':1.e-9,
                                                            'primal_feasibility_tolerance':1.e-9})
    if not fit.success:
        raise RuntimeError(fit.message)

    # Recompute the primal upper bound directly, ignoring solver slack variables.
    weights = fit.x[:columns].reshape(classes, methods).clip(0.)
    weights /= weights.sum(1, keepdims=True)
    absolute = abs(np.einsum('ipm,pm->ip', error, weights[groups])).mean(1)
    ratios = rows@absolute - np.einsum('sgm,gm->s', slack, weights)
    upper = float(ratios.max())

    # A feasible panel distribution and signed supports give a global lower bound
    # by minimizing the resulting linear form separately on each simplex.
    dual = -fit.ineqlin.marginals
    mixing = dual[2*size:].clip(0.)
    mixing /= mixing.sum()
    budget_per_well = mixing@mass
    support = (dual[:size]-dual[size:2*size]).clip(-budget_per_well, budget_per_well)
    costs = -np.einsum('s,sgm->gm', mixing, slack)
    for g in range(classes):
        select = well_groups==g
        costs[g] += support[select]@E[select]
    lower = float(costs.min(1).sum())
    if not (-1.e-9 <= upper-lower < 9.e-8 and np.isfinite(upper)
            and max(abs(weights.sum(1)-1.)) < 1.e-12 and abs(mixing.sum()-1.) < 1.e-12
            and np.all(abs(support) <= budget_per_well)):
        raise ArithmeticError(f'No tight enclosure from primal {upper} and dual {lower}')
    # Outward rounding allowance for the two feasible evaluations in binary64.
    return dict(lower=lower-1.e-9, upper=upper+1.e-9, weights=weights,
                iterations=fit.nit, panels=len(rows), active_grids=n)
