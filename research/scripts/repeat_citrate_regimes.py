"""Learn simplex weights conditional on the direction of citrate disagreement."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from scripts.repeat_citrate_redistribution import choice


ARMS = ('constant', 'first', 'second', 'rotated', 'free', 'strong', 'uniform', 'joint')
NAMES = ['regime/'+k for k in ARMS[:-1]]+['regime547']


def donor_weights(donors):
    people, inv, counts = np.unique(donors, return_inverse=True, return_counts=True)
    return 1./(len(people)*counts[inv])


def design(x, donors, query, mode):
    """Estimate the two discrepancy scales once per outer training split."""
    def delta(p):
        return (p[:, :2, :2].mean(1)-p[:, 2:, :2].mean(1))/p[:, 0].sum(1)[:, None]

    scale = np.maximum(1.e-6, donor_weights(donors) @ abs(delta(x)))

    def membership(p):
        d = delta(p)
        a, b = (.5+.5*d/(abs(d)+scale)).T
        if mode == 'constant':
            return np.ones((len(p), 1))
        if mode in ('first', 'second'):
            t = a if mode == 'first' else b
            return np.column_stack((1-t, t))
        return np.column_stack(((1-a)*(1-b), a*(1-b), (1-a)*b, a*b))

    u = membership(x)
    return np.roll(u, 1, axis=0) if mode=='rotated' else u, membership(query), scale


def fit(x, y, weight, membership, anchor, scale, penalty):
    """Solve the weighted L1 problem and check a dual bound on the same objective."""
    rows = membership.shape[1]
    count = rows*6
    # Subtract the observed profile from every expert using the row-sum constraint.
    residual = np.einsum('ir,iek->ikre', membership, (x-y[:, None])/scale)
    matrix = residual.reshape(-1, count)
    target = np.zeros(len(matrix))
    costs = np.repeat(weight*.5, 6)
    if penalty:
        matrix = np.vstack([matrix, np.eye(count)])
        target = np.r_[target, np.tile(anchor, rows)]
        costs = np.r_[costs, np.full(count, .5*penalty/rows)]
    absolute = sparse.eye(len(matrix), format='csr')
    inequalities = sparse.bmat([[matrix, -absolute], [-matrix, -absolute]], format='csr')
    rhs = np.r_[target, -target]
    sums = np.kron(np.eye(rows), np.ones((1, 6)))
    equality = sparse.hstack([sums, sparse.csr_matrix((rows, len(matrix)))], format='csr')
    objective = np.r_[np.zeros(count), costs]

    def solve(method):
        lp = linprog(objective, inequalities, rhs, equality, np.ones(rows), method=method,
                     options={'primal_feasibility_tolerance':1.e-9, 'dual_feasibility_tolerance':1.e-9})
        if not lp.success:
            raise ArithmeticError(lp.message)
        return lp

    lp = solve('highs-ds')
    interior = solve('highs-ipm')
    matrix_weights = lp.x[:count].reshape(rows, 6)
    if np.min(lp.x)<-1.e-8 or abs(matrix_weights.sum(1)-1.).max()>1.e-8:
        raise ArithmeticError('Invalid mixture weights')
    w = np.maximum(matrix_weights, 0.)
    w /= w.sum(1, keepdims=True)
    predicted = np.einsum('ie,iek->ik', membership @ w, x)
    direct = weight @ (.5*abs(predicted-y).sum(1))/scale+penalty*.5*abs(w-anchor).sum()/rows

    # For any |v| <= costs, the rowwise minimum of M^T v bounds the
    # primal minimum on the product of simplices after subtracting v^T target.
    multipliers = lp.ineqlin.marginals
    slack = rhs-inequalities @ lp.x
    first, second = np.split(multipliers, 2)
    v = np.clip(second-first, -costs, costs)
    dual = (matrix.T @ v).reshape(rows, 6).min(1).sum()-v @ target
    complement = max(abs(multipliers*slack).max(), abs(lp.lower.marginals*lp.x).max())
    gap = max(abs(direct-lp.fun), abs(direct-dual), complement, -slack.min())
    difference = abs(direct-interior.fun)
    if not max(gap, difference)<1.e-6:
        raise ArithmeticError((gap, difference))
    return w, dict(objective=float(direct), dual=float(dual), gap=float(gap),
                   interior=float(interior.fun), interior_gap=float(difference))


def predict(donors, x, y, query):
    """The receiving specimens contribute only their six unaltered forecast rows."""
    for p in (x, query):
        if (p.ndim!=3 or p.shape[1:]!=(6,6) or not len(p) or not np.isfinite(p).all()
                or p.min() < 0 or np.min(p.sum(2)) <= 0 or np.max(np.ptp(p.sum(2), axis=1))>1.e-10):
            raise ValueError('Require six complete, nonnegative profiles with equal mass')
    if (donors.shape!=(len(x),) or y.shape!=(len(x),6) or not np.isfinite(y).all() or y.min()<0
            or np.max(abs(x[:,0].sum(1)-y.sum(1)))>1.e-10):
        raise ValueError('Invalid training panel')
    anchor = choice(x, donors, y)
    weight = donor_weights(donors)
    spread = .5*abs(x-x.mean(1, keepdims=True)).sum(2).mean(1)
    scale = max(float(weight @ spread), 1.e-9)
    penalty = .125/np.sqrt(len(np.unique(donors)))
    forecasts, methods = [], {}
    for mode, name in zip(ARMS, NAMES, strict=True):
        u, v, scales = design(x, donors, query, mode)
        center = np.full(6, 1/6) if mode=='uniform' else anchor
        strength = penalty*{'free':0., 'strong':4.}.get(mode, 1.)
        w, checks = fit(x, y, weight, u, center, scale, strength)
        applied = v @ w
        forecasts.append(np.einsum('ie,iek->ik', applied, query))
        methods[name] = dict(weights=applied.tolist(), learned=w.tolist(), **checks)
    return np.stack(forecasts), dict(anchor=anchor.tolist(), scale=scale, coordinates=scales.tolist(),
                                      methods=methods)


def limits(donors, x, y):
    """Hindsight only. Each person or tumor may choose its own optimal weights."""
    def minimum(indices):
        n = len(indices)
        _, info = fit(x[indices], y[indices], np.full(n, 1/n), np.ones((n, 1)),
                      np.full(6, 1/6), 1., 0.)
        return info
    by_person = [minimum(np.flatnonzero(donors==d)) for d in np.unique(donors)]
    by_tumor = [minimum([j]) for j in range(len(x))]
    return dict(donor=[v['objective'] for v in by_person], tumor=[v['objective'] for v in by_tumor],
                donor_checks=by_person, tumor_checks=by_tumor)
