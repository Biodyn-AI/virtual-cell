"""Cross-fitted local convex stacking for completion of drug viability grids."""
import hashlib
import numpy as np
from scipy.optimize import minimize


def groups(rows):
    """Union duplicate line–pair groups and known plate groups within a laboratory."""
    parent = list(range(len(rows['id'])))

    def partition(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, site in enumerate(rows['site']):
        keys = [(site, rows['line'][i], rows['pair'][i])]
        if rows['plate'][i]:
            keys.append((site, rows['plate'][i]))
        for key in keys:
            parent[partition(i)] = partition(first.setdefault(key, i))
    members = {}
    for i in range(len(parent)):
        members.setdefault(partition(i), []).append(i)
    return list(members.values())


def folds(rows):
    """Allocate entire components, balancing acquisition counts within each site."""
    components = groups(rows)
    out = np.empty(len(rows['id']), dtype=int)
    for site in np.unique(rows['site']):
        items = [g for g in components if rows['site'][g[0]] == site]

        def order(g):
            key = '327/'+site+'/'+'|'.join(sorted(rows['id'][g]))
            return -len(g), hashlib.sha256(key.encode()).digest()

        sizes = np.zeros(4, dtype=int)
        for g in sorted(items, key=order):
            i = sizes.argmin()
            out[g] = i
            sizes[i] += len(g)
    return out


def fit_weights(x, y, mass, center=None):
    """Fit on individual dose values, checking the simplex optimality condition."""
    n, m = x.shape
    if (not n or m<2 or y.shape!=(n,) or mass.shape!=(n,) or mass.min()<0
            or not np.isclose(mass.sum(),1.) or not np.isfinite(x).all()
            or not np.isfinite(y).all()):
        raise ValueError('Require finite forecasts, targets and normalized weights')
    prior = np.zeros(m) if center is None else np.asarray(center)
    if prior.shape != (m,) or not np.isfinite(prior).all():
        raise ValueError('Require one penalty center per method')
    residual = x-y[:, None]

    def objective(w):
        gap = residual @ w
        scale = np.hypot(gap, .5)
        penalty = w-prior
        return mass @ scale+.5*(penalty @ penalty), (mass*gap/scale) @ residual+penalty

    solution = minimize(objective, np.ones(m)/m, jac=True, method='SLSQP',
                        bounds=[(0.,1.)]*m, options={'maxiter':1000,'ftol':1.e-13},
                        constraints={'type':'eq','fun':lambda w:w.sum()-1.,
                                     'jac':lambda w:np.ones_like(w)})
    w = solution.x.clip(0.)
    w /= w.sum()
    # The tangent to this convex objective bounds the remaining improvement.
    # Its minimum on the simplex is attained at a coordinate vector.
    derivative = objective(w)[1]
    suboptimality = w @ derivative-derivative.min()
    if not solution.success or not np.isfinite(suboptimality) or suboptimality>1.e-6:
        raise ArithmeticError(f'{solution.message}, optimality gap {suboptimality}')
    return w, float(suboptimality)
