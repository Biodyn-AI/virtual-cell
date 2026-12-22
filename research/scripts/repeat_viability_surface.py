"""Joint robust completion on the six single and nine combination positions."""
from itertools import product

import numpy as np


FIXED = np.array([.25, .30, .10])
REMOVED = {'no_slope': 0, 'no_curve': 1, 'no_order': 2}
VARIANTS = ('joint', *REMOVED, 'no_axis', 'uncensored', 'squared', 'uniform')
CONTROLS = ('fixed', 'shared', 'rows', 'pairs', 'split', *VARIANTS[1:], 'rotated')
OBSERVED = np.array([0, 1, 2, 3, 4, 5, 6, 8, 12, 14])
MISSING = np.array([7, 9, 10, 11, 13])
SWAP = np.array([3, 4, 5, 0, 1, 2, 6, 9, 12, 7, 10, 13, 8, 11, 14])
RIDGE = .04

# Active triples only. There is no assumed distance to a zero-partner dose.
_INDEX = np.arange(9).reshape(3, 3)
_LINES = np.concatenate((_INDEX.T, _INDEX))
_SLOPES = np.diff(np.eye(9)[_LINES], axis=1).reshape(12, 9)
_CURVE = np.diff(np.eye(9)[_LINES], n=2, axis=1).reshape(6, 9)
_ORDER = np.diff(np.eye(15)[np.vstack((np.arange(6).reshape(2, 3), 6+_LINES))],
                 axis=1).reshape(16, 15)


def transpose(z):
    return z[:, SWAP]


def _geometry(x, coupled=True):
    """Return reference levels and the linear map from displacements to G."""
    a, b = x[:, 0], x[:, 1]
    reference = np.column_stack((a, b, (a[:, :, None]*b[:, None, :]/100.).reshape(-1, 9)))
    operator = np.tile(np.eye(15)[6:], (len(x), 1, 1))
    if coupled:
        i, j = np.unravel_index(np.arange(9), (3, 3))
        operator[:, np.arange(9), i] = -b[:, j]/100.
        operator[:, np.arange(9), 3+j] = -a[:, i]/100.
    return reference, operator


def _quadratic(x, penalty, mode):
    reference, operator = _geometry(x, mode != 'no_axis')
    delta = np.repeat(np.diff(x, axis=2), 3, axis=1).reshape(-1, 12)
    strength = penalty[:, 0, None]/(1.+(delta/25.)**2) if mode != 'uniform' else penalty[:, 0, None]
    slope = _SLOPES @ operator
    bend = _CURVE @ operator
    hessian = (RIDGE*np.eye(15) + slope.swapaxes(1, 2) @ (strength[:, :, None]*slope)
               + penalty[:, 1, None, None]*(bend.swapaxes(1, 2) @ bend))
    return reference, hessian


def _derivatives(u, reference, hessian, observed, upper, order, threshold, *, value_only=False):
    """The piecewise quadratic objective is continuously differentiable everywhere."""
    z = reference+u
    residual = z[:, OBSERVED]-observed
    free = ~upper | (residual < 0.)
    residual = np.where(free, residual, 0.)
    score = np.clip(residual, -threshold, threshold)
    differences = z @ _ORDER.T
    violation = np.maximum(differences, 0.)
    linear = np.einsum('ijk,ik->ij', hessian, u)
    value = (.5*(linear*u).sum(1) + (score*(residual-.5*score)).sum(1)
             + .5*order*(violation**2).sum(1))
    if value_only:
        return value
    gradient = linear+order[:, None]*(violation @ _ORDER)
    gradient[:, OBSERVED] += score
    curvature = hessian+_ORDER.T @ ((order[:, None]*(differences > 0.))[:, :, None]*_ORDER)
    curvature[:, OBSERVED, OBSERVED] += free & (np.abs(residual) <= threshold)
    return value, gradient, curvature


def solve(x, corners, scope, penalty, mode='joint'):
    """Solve each 15-variable problem independently. Return levels and gradient norms."""
    x = np.asarray(x, dtype=float)
    penalty = np.broadcast_to(np.asarray(penalty, dtype=float), (len(x), 3))
    if (mode not in VARIANTS or x.shape != (len(x), 2, 3) or not len(x)
            or np.shape(corners) != (len(x), 4) or np.shape(scope) != (len(x),)
            or not np.isin(scope, (0., .5, 1.)).all() or not np.isfinite(x).all()
            or not np.isfinite(corners).all() or not np.isfinite(penalty).all()
            or np.any(penalty < 0.)):
        raise ValueError('Require finite visible inputs, reporting flag and three nonnegative penalties')
    reference, hessian = _quadratic(x, penalty, mode)
    measurements = np.column_stack((x.reshape(-1, 6), corners))
    upper = (measurements == 100.) & (np.asarray(scope)[:, None] == 0.) & (mode != 'uncensored')
    threshold = np.inf if mode == 'squared' else 8.
    displacement = np.zeros_like(reference)
    norms = np.full(len(x), np.inf)
    active = np.arange(len(x))

    def evaluate(indices, u, value_only=False):
        return _derivatives(u, reference[indices], hessian[indices], measurements[indices],
                            upper[indices], penalty[indices, 2], threshold, value_only=value_only)

    for _ in range(80):
        cost, grad, matrix = evaluate(active, displacement[active])
        norms[active] = np.linalg.norm(grad, axis=1)
        if not np.isfinite(norms[active]).all():
            raise ArithmeticError('Nonfinite gradient')
        pending = norms[active] > 1.e-7
        active = active[pending]
        if not len(active):
            return reference+displacement, norms
        # A full Newton step is exact within one active region. Dampen only
        # steps that cross a boundary and fail the Armijo decrease check.
        step = np.linalg.solve(matrix[pending], -grad[pending, :, None])[:, :, 0]
        predicted = (grad[pending]*step).sum(1)
        update = np.arange(len(active))
        for _ in range(48):
            idx = active[update]
            trial = displacement[idx]+step[update]
            actual = evaluate(idx, trial, value_only=True)
            before = cost[pending][update]
            rounding = 32.*np.finfo(float).eps*np.maximum(1., before)
            accept = actual <= before+1.e-4*predicted[update]+rounding
            displacement[idx[accept]] = trial[accept]
            update = update[~accept]
            if not len(update):
                break
            step[update] *= .5
            predicted[update] *= .5
        else:
            raise ArithmeticError('Newton line search did not converge')
    raise ArithmeticError('Surface solution failed the gradient bound')


def report(z, scope):
    return np.clip(z[:, MISSING], 0., np.where(np.asarray(scope)[:, None] == 0., 100., np.inf))


def design(x, corners, scope, z=None):
    """Paired tabular comparison, both drug orders in matching target order."""
    singles = np.concatenate((x, x[:, ::-1])).astype(float)
    values = np.concatenate((corners, corners[:, [0, 2, 1, 3]]))
    raw = np.column_stack(((singles.reshape(-1, 6)-75.)/50., (values-75.)/50.,
                           2.*np.tile(scope, 2)-1.))
    if z is None:
        return raw
    fitted = np.concatenate((z, transpose(z)))
    base, operator = _geometry(singles)
    gap = np.einsum('ijk,ik->ij', operator, fitted-base)
    return np.column_stack((raw, (fitted-75.)/50., gap/20.))


def grid(mode):
    axes = [[.05, .25, 1.25], [.05, .30, 1.80], [.02, .10, .50]]
    if mode in REMOVED:
        axes[REMOVED[mode]] = [0.]
    return np.array(list(product(*axes)))


def calibrate(losses, candidates, pairs, scope):
    """Calibrate in log space from training-only held-position errors."""
    scope = np.asarray(scope)
    if (set(scope) != {0., 1.} or losses.shape != (len(scope), len(candidates))
            or len(pairs) != len(scope) or not np.isfinite(losses).all()):
        raise ValueError('Expect complete historical training errors in both groups')

    def collapse(mask):
        labels = np.asarray(pairs)[mask]
        return np.stack([losses[mask][labels == k].mean(0) for k in np.unique(labels)])

    def select(errors):
        mass = np.exp(-(errors-errors.min())/.10)
        keep = (candidates > 0.).all(0)
        chosen = np.zeros(3)
        chosen[keep] = np.exp(np.average(np.log(candidates[:, keep]), weights=mass, axis=0))
        return chosen

    groups = [collapse(scope == k) for k in (0., 1.)]
    means = np.stack([g.mean(0) for g in groups])
    shared = np.tile(select(means.mean(0)), (2, 1))
    split = np.stack([select(v) for v in means])
    return dict(shared=shared, split=split, joint=np.sqrt(shared*split),
                rows=np.tile(select(losses.mean(0)), (2, 1)),
                pairs=np.tile(select(np.concatenate(groups).mean(0)), (2, 1)))
