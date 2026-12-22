"""Calibrate recurring RNA changes against fraction differences shared across studies."""
import numpy as np


def signature(axis, d, gap, y, size=19301):
    """Align the three historical contrasts. Unseen genes supply no evidence."""
    if (d.shape != gap.shape or d.shape != y.shape or len(axis) != len(d)
            or np.any(np.diff(axis) <= 0) or axis[0] < 0 or axis[-1] >= size):
        raise ValueError('Historical atlas alignment')
    source = np.zeros((size, 3))
    source[axis] = np.column_stack([x.mean(axis=1) for x in (d, gap, y)])
    return source


def project(x, keep, y, penalty=.05):
    """Standardize each historical response by its RMS on training chromosomes."""
    train = x[keep]
    norm = np.maximum(1.e-6, np.sqrt(np.mean(train**2, axis=0)))
    z = train / norm
    weights = np.linalg.solve(z.T @ z + (len(z)*penalty)*np.eye(z.shape[1]), z.T @ y)
    return (x[~keep] / norm) @ weights


def features(visible, groups, q, pair, history):
    """Row k can use repeated measurements of genes outside its fold only."""
    r, n, _ = visible.shape
    if (q not in (.1, 1.) or set(groups) != set(range(4)) or pair.shape != (n, r, 2)
            or history.shape[0] != n or history.shape[2] != 3):
        raise ValueError('Inconsistent historical features')
    values = visible.transpose(1, 0, 2)
    d, full = np.moveaxis(pair, -1, 0)
    g = full - d
    dh, gh, yh = np.moveaxis(history, -1, 0)
    x = np.empty((n, r, 16))
    for fold in range(4):
        train = groups != fold
        fit = values[train]
        if not (fit > 0).any(0).all():
            raise ValueError('Empty library')
        med = np.nanmedian(np.where(fit > 0, fit, np.nan), axis=0)
        t, p, e = np.moveaxis(np.log2(1 + values / (q * med)), -1, 0)
        delta, gap = (e-t)[train], (t-p)[train]
        stable_gap = project(gh, train, gap.mean(1))
        stable_delta = project(dh, train, delta.mean(1))
        gd = project(yh-dh, train, gap.mean(1))
        # Decrease the contribution of the initial gap when it is very dispersed.
        units = np.log2(1 + 1/q) / np.log2(11.)
        spread = np.std(gap) / np.sqrt(units)
        amplitude = np.std(delta) / np.sqrt(units)
        beta = .5 / (1. + (spread / .78)**2)
        reliability = np.mean([np.mean(delta[:, k]*delta[:, j]) for k in range(r)
                               for j in range(k)]) / max(1.e-9, np.mean(delta**2))
        alpha = .85 + .15*np.clip(reliability, 0., 1.)
        sel = ~train
        def common(a):
            return np.broadcast_to(np.asarray(a).reshape(-1, 1), d[sel].shape)
        basic = alpha*d[sel] + beta*g[sel]
        adjusted = basic - beta*.6*common(stable_gap)
        x[sel] = np.stack([d[sel], g[sel], basic, adjusted,
                           t[sel], p[sel], e[sel], (e-t)[sel], (t-p)[sel],
                           common(stable_gap), common(stable_delta), common(gd),
                           common(reliability), common(spread), common(amplitude),
                           common(beta)], axis=2)
    return x


# The competing fits can see the same training experiments, measured triple
# and gene-specific summaries as the structured calibration.
TREES = {
    'median_transfer': (12, False, 'reg:absoluteerror'),
    'median_correction': (12, True, 'reg:absoluteerror'),
    'squared_correction': (12, True, 'reg:squarederror'),
    'context_correction': (16, True, 'reg:absoluteerror'),
}
METHODS = ['fraction_calibration', 'fraction_smooth', 'fraction_persistent',
           'fraction_no_history', *TREES]


def learn(x, y, weights):
    from xgboost import XGBRegressor
    fits = {}
    for key, (width, residual, objective) in TREES.items():
        reg = XGBRegressor(n_estimators=80, max_depth=4, learning_rate=.08, reg_lambda=15,
                           n_jobs=1, objective=objective, random_state=842, tree_method='hist')
        target = y - x[:, 2] if residual else y
        fits[key] = reg.fit(x[:, :width], target, sample_weight=weights)
    return fits


def predict(x, fits):
    rows = x.reshape(-1, 16)
    d, g, basic, adjusted = rows[:, :4].T
    stable, response, redistribution = rows[:, 9:12].T
    reliability, spread, amplitude = rows[:, 12:15].T
    rho = np.clip(reliability, 0., 1.)
    confidence = np.minimum(1., rho / .15)
    noise = amplitude**2 * (1-rho)
    shrink = noise**2 / (noise**2 + .26**2)
    a = .975 - .51*shrink + .02*rho
    b = .5/(1+(spread/.515)**6) + .22*shrink
    local = a*d + b*g
    calibrated = confidence * (local + .18*(1-rho)*response
                               + rho*b*(.62*redistribution - .72*stable))
    predictions = [calibrated, basic, adjusted, confidence*local]
    for key, (width, residual, _) in TREES.items():
        values = fits[key].predict(rows[:, :width])
        predictions.append(values + basic if residual else values)
    return np.column_stack(predictions).reshape(*x.shape[:-1], len(METHODS))
