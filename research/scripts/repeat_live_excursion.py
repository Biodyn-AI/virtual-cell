"""Two-hour split forecast from new lows relative to the cell's own recent range."""
import numpy as np
from scipy.special import expit, logit
from scripts.repeat_live_affine import anchor, balanced
from scripts.repeat_live_selective import groups, project

ARMS = ('calibration', 'linear', 'shape', 'speed', 'no_area', 'no_shape', 'peak',
        'step', 'rotated', 'weak', 'strong', 'budget', 'sum', 'joint')
METHODS = tuple('excursion_' + k for k in ARMS)


def cues(x, mode='low'):
    """Previous log range subtracted from peak decline gives the depth of a new low."""
    span = x[:, 26:28]
    if mode == 'low':
        decline = -x[:, 21:23] - span
    elif mode == 'peak':
        decline = -x[:, 21:23]
    elif mode == 'step':
        decline = -x[:, 17:19]
    else:
        raise ValueError('Unknown shape reference')
    depth = np.log1p(np.maximum(decline, 0.) / (.05 + span))
    speed = np.log((.05 + x[:, 23]) / (.05 + x[:, 24]))
    return np.column_stack([depth, speed])


def rotate(values, field, hour, ix):
    shifted = np.empty_like(values)
    for ids in groups(np.ones(len(field), bool), field, hour):
        order = ids[np.argsort(ix[ids])]
        shifted[order] = values[np.roll(order, 1)]
    return shifted


def products(values):
    i, j = np.triu_indices(values.shape[1], 1)
    return np.column_stack([values, values[:, i] * values[:, j]])


def fit(values, base, field, y, ridge):
    """Solve the small, strictly convex offset problem with damped Newton steps."""
    n = len(y)
    weights = balanced(field)
    center = np.average(values[:n], axis=0, weights=weights)
    variance = np.average((values[:n] - center)**2, axis=0, weights=weights)
    sd = np.sqrt(variance).clip(1.e-6)
    design = np.column_stack([np.ones(len(values)), ((values-center)/sd).clip(-4., 4.)])
    x = design[:n]
    offset = logit(base.clip(1.e-5, .99999))
    coef = np.zeros(x.shape[1])
    def objective(c):
        score = offset[:n] + x @ c
        return weights @ (np.logaddexp(0., score) - y*score) + .5*ridge*(c @ c)
    for step in range(60):
        prob = expit(offset[:n] + x @ coef)
        grad = x.T @ (weights * (prob-y)) + ridge*coef
        residual = float(np.max(abs(grad)))
        if residual < 1.e-8:
            break
        curvature = weights * prob * (1.-prob)
        hessian = (x.T * curvature) @ x + ridge*np.eye(len(coef))
        delta = np.linalg.solve(hessian, grad)
        if grad @ delta > 1.e-9:
            # Backtrack only when the predicted gain exceeds numerical noise.
            previous = objective(coef)
            while objective(coef-delta) > previous - .01*(grad @ delta):
                delta *= .5
        coef -= delta
    else:
        raise ArithmeticError('Offset model failed the stationarity check')
    update = (design[n:] @ coef).clip(-np.log(16.), np.log(16.))
    return expit(offset[n:] + update), dict(coefficients=coef.tolist(), center=center.tolist(),
                                           sd=sd.tolist(), gradient=residual, steps=step)


def forecasts(x, z, field, ix, y):
    """Fit separately per panel. Labels must stop at the end of the earlier block."""
    n = len(y)
    size = len(x)
    if (x.shape != (size, 30) or z.shape != (size, 10) or field.shape != (size,)
            or ix.shape != (size,) or len(np.unique(ix)) != size
            or not np.isfinite(x).all() or np.any(x[:, [23, 24, 26, 27]] < 0.)
            or not 0 <= z.min() <= z.max() <= 1 or y.shape != (n,)
            or not np.isin(y, [0, 1]).all()
            or not np.array_equal(np.unique(x[:n, 0]), np.arange(24, 36, 2))
            or not np.array_equal(np.unique(x[n:, 0]), np.arange(36, 48, 2))):
        raise ValueError('Expected aligned, early-label-only division panels')
    x = np.asarray(x, dtype=float)
    b = anchor(z[:, [0, 1, 4, 9]].astype(float), int(y.sum()))
    warning = b/(.03+b)
    raw = cues(x)
    columns = {'calibration': [3], 'shape': [0, 1, 3], 'speed': [2, 3],
               'no_area': [1, 2, 3], 'no_shape': [0, 2, 3]}
    pred, coefficients = {}, {}
    for arm in ARMS:
        if arm in ('budget', 'sum'):
            continue
        shape = raw
        if arm in ('peak', 'step'):
            shape = cues(x, arm)
        elif arm == 'rotated':
            shape = rotate(raw, field, x[:, 0], ix)
        matrix = np.column_stack([shape, warning])[:, columns.get(arm, slice(None))]
        if arm != 'linear':
            matrix = products(matrix)
        ridge = {'weak': 16., 'strong': 256.}.get(arm, 64.)
        pred[arm], coefficients[arm] = fit(matrix, b, field[:n], y, ridge)
    pred['budget'] = pred['joint'].copy()
    pred['sum'] = pred['joint'].copy()
    for ids in groups(np.ones(size-n, bool), field[n:], x[n:, 0]):
        original = b[n:][ids]
        q = pred['joint'][ids]
        if q @ q > original @ original:
            pred['budget'][ids] *= np.linalg.norm(original) / np.linalg.norm(q)
        pred['sum'][ids] = project(q, original, cap=False)
    return np.column_stack([pred[k] for k in ARMS]), coefficients
