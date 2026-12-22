"""Learn reference-only shifts and slopes on cumulative log odds."""
from itertools import combinations

import numpy as np
from scipy.special import expit, logit
from scripts.repeat_surface_score import GRID, WIDTHS


DIRECTIONS = ('odds_offset', 'odds_visible', 'odds_linear', 'odds_light', 'odds_middle', 'odds_heavy')
METHODS = DIRECTIONS + ('odds_common', 'odds_restricted', 'odds_shift', 'odds_strong',
                        'odds_permuted', 'panel_odds')
SETTINGS = [(1, 600), (61, 1000), (75, 1000), (203, 300), (203, 1500), (203, 7500)]


def derivatives(p):
    """Derivatives for an additive log-odds change and a change of slope."""
    shift = p*(1-p)
    return np.stack((shift, shift*logit(np.where(shift > 0, p, .5))), axis=-1)


def adjust(p, correction):
    """A positive slope preserves CDF order without any projection step."""
    shift, slope = correction.T
    return expit(logit(p)*(1 + np.clip(slope, -.5, .5)[:, None]) + np.clip(shift, -1.5, 1.5)[:, None])


def solve(x, j, target, penalty, *, shift_only=False):
    """Collapse threshold observations before the ridge solve."""
    d = 1 if shift_only else 2
    width = x.shape[1]
    normal = np.empty((d*width, d*width))
    rhs = np.empty(d*width)
    for i in range(d):
        sl = slice(i*width, (i+1)*width)
        kernel = j[:, :, i] * WIDTHS
        rhs[sl] = x.T @ (kernel*target).sum(1)
        for k in range(i+1):
            other = slice(k*width, (k+1)*width)
            scale = (kernel*j[:, :, k]).sum(1)
            block = x.T @ (scale[:, None]*x)
            if i == k:
                ridge = max(1e-8, scale.mean())*penalty
                block.flat[::width+1] += ridge
                block[0, 0] -= .9*ridge
            normal[sl, other] = block
            normal[other, sl] = block.T
    coef = np.zeros((2, width))
    coef[:d] = np.linalg.solve(normal, rhs).reshape(d, width)
    return coef


def standardize(x):
    rng = np.random.default_rng(356)
    return (x.mean(0), x.std(0).clip(.001), rng.normal(size=(74, 128))/np.sqrt(74),
            rng.uniform(0, 2*np.pi, size=128))


def expand(x, transform):
    center, sd, freq, phase = transform
    z = ((x-center)/sd).clip(-4, 4)
    return np.column_stack([np.ones(len(z)), z, np.sqrt(2.)*np.cos(z @ freq + phase)])


def weights(gram, direction, penalty):
    """Solve the small sub-simplex problem by checking possible positive supports."""
    matrix = gram + np.diag(penalty*np.diag(gram))
    keep = np.flatnonzero(np.diag(matrix) > 0)
    scale = max(abs(direction).max(), abs(matrix).max(), 1.e-15)
    for count in range(len(keep)+1):
        for chosen in combinations(keep, count):
            idx = list(chosen)
            vector = np.zeros(len(gram))
            if idx:
                part = matrix[np.ix_(idx, idx)]
                unconstrained = np.linalg.solve(part, direction[idx])
                if unconstrained.sum() > 1:
                    normal = np.linalg.solve(part, np.ones(count))
                    unconstrained -= normal*((unconstrained.sum()-1)/normal.sum())
                if np.any(unconstrained < 0):
                    continue
                vector[idx] = unconstrained
                vector /= max(1., vector.sum())
            # The linearized objective must not improve at any simplex vertex.
            gradient = matrix @ vector - direction
            if (gradient @ vector - min(0., gradient.min())) <= 1e-9*scale:
                return vector
    raise ArithmeticError('No verified optimum for reference weights')


def fit_bank(x, p, residuals, permutation):
    transform = standardize(x)
    design = expand(x, transform)
    models = {}
    for key in ('joint', 'shift', 'permuted'):
        coefs = [np.empty((7, 2, width)) for width, _ in SETTINGS]
        for m in range(7):
            j = derivatives(p[:, m])
            delta = residuals[:, m] if key != 'permuted' else residuals[permutation, m]
            for a, (width, penalty) in enumerate(SETTINGS):
                coefs[a][m] = solve(design[:, :width], j, delta, penalty, shift_only=key == 'shift')
        models[key] = coefs
    return dict(transform=transform, models=models)


def changes(x, p, model, m):
    """Six directions of forecast change for one marker."""
    return np.stack([adjust(p, x[:, :w.shape[2]] @ w[m].T)-p for w in model], axis=0)


def train(x, p, y):
    """Learn weights from predictions of entirely omitted reference participants."""
    n = len(x)
    if (n % 128 or n < 512 or x.shape != (n, 74) or p.shape != (n, 7, len(WIDTHS))
            or y.shape != (n, 7) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or np.any(np.diff(p, axis=-1) < 0)):
        raise ValueError('Require aligned reference participants and cumulative estimates')
    p = p.astype(float)
    residuals = (y[:, :, None] <= GRID[:-1])-p
    rng = np.random.default_rng(35601)
    order = np.concatenate([rng.permutation(16)+k for k in range(0, n, 16)])
    grams = {k: np.zeros((7, 6, 6)) for k in ('joint', 'shift', 'permuted')}
    rhs = {k: np.zeros((7, 6)) for k in grams}
    folds = []
    for fold in range(4):
        held = np.arange(n)//128 % 4 == fold
        used = ~held
        folds.append((set(np.flatnonzero(held[::128])), set(np.flatnonzero(used[::128]))))
        # Permuting only within blocks preserves the training subset exactly.
        mapping = np.cumsum(used)-1
        assert np.all(used[order[used]])
        fit = fit_bank(x[used], p[used], residuals[used], mapping[order[used]])
        q = expand(x[held], fit['transform'])
        for key, model in fit['models'].items():
            for m in range(7):
                diff = changes(q, p[held, m], model, m)
                weighted = (diff*WIDTHS).reshape(6, -1)
                grams[key][m] += weighted @ diff.reshape(6, -1).T / n
                rhs[key][m] += weighted @ residuals[held, m].ravel() / n
    bank = fit_bank(x, p, residuals, order)
    def fitted(key='joint', strength=.25, count=6):
        result = np.zeros((7, 6))
        for m in range(7):
            result[m, :count] = weights(grams[key][m, :count, :count], rhs[key][m, :count], strength)
        return result
    common = weights(grams['joint'].mean(0), rhs['joint'].mean(0), .25)
    bank.update(folds=folds, grams=grams, rhs=rhs, weights={
        'odds_common': np.tile(common, (7, 1)), 'odds_restricted': fitted(count=2),
        'odds_shift': fitted('shift'), 'odds_strong': fitted(strength=1.),
        'odds_permuted': fitted('permuted'), 'panel_odds': fitted()})
    return bank


def apply(bank, x, baseline):
    q = expand(x, bank['transform'])
    baseline = baseline.astype(float)
    estimates = {k: np.empty_like(baseline) for k in METHODS}
    for m in range(7):
        p = baseline[:, m]
        delta = {key: changes(q, p, model, m) for key, model in bank['models'].items()}
        for name, direction in zip(DIRECTIONS, delta['joint'], strict=True):
            estimates[name][:, m] = p+direction
        for name, w in bank['weights'].items():
            kind = name[5:] if name in ('odds_shift', 'odds_permuted') else 'joint'
            estimates[name][:, m] = p + np.tensordot(w[m], delta[kind], axes=1)
    for value in estimates.values():
        np.clip(value, 0., 1., out=value)
        if np.diff(value, axis=-1).min() < -1e-13:
            raise ArithmeticError('Invalid distribution')
        np.maximum.accumulate(value, axis=-1, out=value)
    return estimates
