"""Check whether a recording's calibration error persists into the next six hours."""
from itertools import combinations
from math import factorial, prod

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit

METHODS = ('base', 'global', 'intercept', 'slope', 'ranked_depth7', 'intact_pool', 'local')


def design(z):
    if z.ndim != 2 or z.shape[1] != 4 or not 0 <= z.min() <= z.max() <= 1:
        raise ValueError('Require four probability columns')
    pilot, recent = logit(z[:, :2].clip(1e-5, .99999)).T
    tree, pool = z[:, 2:].T
    base = logit(((tree + pool)/2).clip(1e-5, .99999)) + (recent-pilot)/2
    return base, np.column_stack((np.ones(len(z)), (tree-pool)/(tree+pool+1e-5)))


def fit(offset, x, y, weights):
    """Ridge logistic correction with a fixed offset and a gradient check."""
    coef = np.zeros(x.shape[1])
    if not len(y):
        return coef, 0.
    for _ in range(100):
        p = expit(offset + x @ coef)
        gradient = x.T @ ((p-y)*weights) + coef
        if abs(gradient).max() < 1e-10:
            break
        hessian = x.T @ (x*(p*(1-p)*weights)[:, None]) + np.eye(len(coef))
        step = np.linalg.solve(hessian, gradient)
        # Limit the change in log odds at any training observation.
        coef -= step/max(1., abs(x @ step).max()/2)

    def equations(a):
        u = offset + x @ a
        residual = np.where(y, -expit(-u), expit(u))
        return (x*(residual*weights)[:, None]).sum(0) + a

    check = least_squares(equations, np.zeros_like(coef), xtol=1e-13, gtol=1e-13, ftol=1e-13)
    gap = max(abs(equations(coef)).max(), abs(check.fun).max(), abs(check.x-coef).max())
    if not gap < 1e-8:
        raise ArithmeticError('Correction did not converge')
    return coef, float(gap)


def forecasts(z, fields, early, y):
    if (early.dtype.kind != 'b' or early.shape != fields.shape or len(z) != len(early)
            or len(y) != early.sum() or not np.isin(y, [0, 1]).all() or not 0 < len(y) < len(z)):
        raise ValueError('Only early outcomes are allowed')
    base, x = design(z)
    _, group, counts = np.unique(fields[early], return_counts=True, return_inverse=True)
    wt = len(y)/(len(counts)*counts[group])
    a, worst = fit(base[early], x[early], y, wt)
    common = base + x @ a
    ids, index = np.unique(fields[~early], return_inverse=True)
    slopes = np.zeros((len(ids), 3, 2))
    for j, field in enumerate(ids):
        mask = fields[early] == field
        for k, cols in enumerate(([0], [1], [0, 1])):
            b, gap = fit(common[early][mask], x[early][mask][:, cols], y[mask], np.ones(mask.sum()))
            slopes[j, k, cols] = b
            worst = max(worst, gap)
    local = expit(common[~early, None] + np.einsum('ijk,ik->ij', slopes[index], x[~early]))
    p = np.column_stack((expit(base[~early]), expit(common[~early]), local[:, :2],
                         z[~early, 2:], local[:, 2]))
    return p, slopes[:, 2], worst


def errors(p, b, x, fields, y):
    """Average other-recording losses after scoring each separate assignment."""
    ids = np.unique(fields)
    if len(ids) != len(b) or len(ids) < 2:
        raise ValueError('One coefficient pair per evaluated recording required')
    rows = []
    for i, key in enumerate(ids):
        keep = fields == key
        actual = np.mean((p[keep]-y[keep, None])**2, axis=0)
        others = np.delete(b, i, 0)
        other = expit(logit(p[keep, 1, None]) + x[keep] @ others.T)
        rows.append(np.r_[actual, ((other-y[keep, None])**2).mean()])
    return np.array(rows)


def samples(n):
    if n > 7:
        rng = np.random.default_rng(529)
        return rng.multinomial(n, [1/n]*n, 16384)/n, None
    ways = np.array([np.diff((-1,)+cuts+(2*n-1,))-1
                     for cuts in combinations(range(2*n-1), n-1)])
    mass = np.array([factorial(n)//prod(factorial(int(k)) for k in row) for row in ways])
    assert mass.sum() == n**n
    return ways/n, mass


def _bounds(x, mass):
    tails = np.array([.025, .0125, .003125])
    q = np.column_stack((tails, 1.-tails))
    if mass is None:
        return np.quantile(x, q)
    order = np.argsort(x)
    cdf = mass[order].cumsum()
    return x[order[np.searchsorted(cdf, cdf[-1]*q)]]


def summarize(loss, weights, mass):
    mean = loss.mean(0)
    idx = int(mean[:-1].argmin())
    held = (loss.sum(0)-loss)/(len(loss)-1)
    omitted = held[:, :-1].argmin(1)
    changes = held[np.arange(len(loss)), omitted]-held[:, -1]
    draws = weights @ loss
    rival = draws[:, :-1].min(1)
    gain = rival-draws[:, -1]
    row = dict(index=idx, brier=mean[-1], rival_brier=mean[idx], gain=mean[idx]-mean[-1],
               gain_pct=100*(1-mean[-1]/mean[idx]) if mean[idx] > 0 else None, min_gain=changes.min(), max_gain=changes.max(),
               draws=len(weights) if mass is None else int(mass.sum()))
    for suffix, values in [('', gain), ('_pct', 100*gain/rival if rival.min() > 0 else None)]:
        limits = _bounds(values, mass) if values is not None else [(None, None)]*3
        for name, (lo, hi) in zip(('95', '975', '99375'), limits, strict=True):
            row['low'+name+suffix] = lo
            row['high'+name+suffix] = hi
    return row, list(zip(omitted, changes, strict=True))


def proceed(rows):
    return all(rows[site, 'all', k]['gain'] > 0 and rows[site, 'resolved', k]['high975'] >= 0
               for site in ('Clemson20','Granada') for k in ('global','mismatched'))
