"""Calibrate within-image ranks from strictly earlier simultaneous forecasts."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from scripts.repeat_live_selection import images, menu
from scripts.repeat_live_sequence_order import regression

METHODS = tuple('rank_curve_' + name for name in (
    'common', 'plain', 'no_rank', 'no_score', 'weak', 'strong', 'total', 'peer', 'joint'))


def weights(field):
    """Equal mass per recording with a mean cell weight of one."""
    _, ix, counts = np.unique(field, return_inverse=True, return_counts=True)
    return (len(field) / len(counts)) / counts[ix]


def forward(z, field, hour, simultaneous, y):
    """Return scores for 26–34 h and 36–46 h. Fit each earlier prefix from scratch."""
    n = len(y)
    steps = np.arange(24, 48, 2)
    if (not 0 < n < len(z) or hour.shape != (len(z),) or field.shape != hour.shape
            or simultaneous.shape != (len(z), 3) or not np.isfinite(simultaneous).all()
            or y.ndim != 1 or not np.isin(y, [0, 1]).all()
            or not np.isin(hour[:n], steps[:6]).all() or not np.isin(hour[n:], steps[6:]).all()
            or len(images(field, hour)) != len(steps) * len(np.unique(field))):
        raise ValueError('All twelve historical clocks and only early outcomes required')
    base = menu(z)[:, 0]
    offset = logit(base.clip(.00001, .99999))
    risk = base / (base + .03)
    terms = np.column_stack((simultaneous, simultaneous * risk[:, None]))
    scores = np.full(len(hour), np.nan)
    history = []
    for t in range(26, 38, 2):
        train = hour[:n] <= t - 2
        test = (hour == t) if t < 36 else (hour >= t)
        early = y[train]
        weight = weights(field[:n][train])
        center, sd, slopes = regression(terms[:n][train], weight, early, offset[:n][train], 8.)
        change = ((terms[test] - center) / sd).clip(-4., 4.) @ slopes
        scores[test] = expit(offset[test] + change.clip(-np.log(4.), np.log(4.)))
        record = dict(clock=t, fitted=len(early), events=int(early.sum()), issued=int(test.sum()),
                      mean=center.tolist(), sd=sd.tolist(), slopes=slopes.tolist())
        if t < 36:
            record['held_events'] = int(y[test[:n]].sum())
        history.append(record)
    return scores[(hour > 24) & (hour < 36)], scores[n:], history


def coordinates(s, pilot, field, hour):
    """Use only the eligible scores in the current recording and clock."""
    if not (0. < s.min() <= s.max() < 1.) or not np.isfinite(pilot).all():
        raise ValueError('Interior input probabilities required')
    b = logit(pilot.clip(.00001, .99999))
    z = logit(s)
    upper = np.empty_like(z)
    separation = np.zeros_like(z)
    for ids in images(field, hour):
        if np.ptp(b[ids]) != 0.:
            raise ValueError('Pilot probability varies in the image')
        # rankdata returns one-based average ranks, so subtract half a place.
        r = (rankdata(-s[ids]) - .5) / len(ids)
        upper[ids] = np.maximum(0., np.log(.25 / r))
        if len(ids) > 1:
            second, first = np.partition(z[ids], -2)[-2:]
            separation[ids] = (first - second) / (1. + first - second)
    return np.array([b, z - b, upper, separation])


def fit(columns, y, weight, method):
    """Fit the free coefficients and expand to two intercept/slope/rank triples."""
    b, x, h, d = columns
    shared = method in ('common', 'plain')
    terms = np.column_stack((np.ones(len(x)), x, h))
    if not shared:
        terms = np.hstack((terms * (1.-d[:, None]), terms * d[:, None]))
    columns_per_fit = terms.shape[1]
    enabled = np.arange(columns_per_fit)
    if method in ('no_rank', 'plain'):
        enabled = enabled[enabled % 3 != 2]
    if method == 'no_score':
        enabled = enabled[enabled % 3 != 1]
    penalty = {'weak': 2., 'strong': 32.}.get(method, 8.)
    ridge = penalty if shared else penalty / 2.
    prior = (enabled % 3 == 1).astype(float)
    design = terms[:, enabled]
    bounds = [(None, None) if j % 3 == 0 else (0., None) for j in enabled]

    def objective(coef):
        eta = b + design @ coef
        delta = coef - prior
        loss = weight @ (np.logaddexp(0., eta) - y * eta) + .5 * ridge * (delta @ delta)
        gradient = design.T @ (weight * (expit(eta) - y)) + ridge * delta
        return loss, gradient

    optimum = minimize(objective, prior, bounds=bounds, method='L-BFGS-B', jac=True,
                       options={'ftol': 1.e-15, 'gtol': 1.e-10, 'maxls': 60})
    # A finite precision objective can stop improving before the weighted
    # gradients converge. Refine the same equations on the free coordinates.
    coef = optimum.x.copy()
    constrained = enabled % 3 != 0
    for step in range(9):
        gradient = objective(coef)[1]
        binding = constrained & (coef == 0.)
        free = ~(binding & (gradient >= 0.))
        error = float(np.max(abs(gradient[free])))
        if error < 1.e-8 or step == 8:
            break
        p = expit(b + design @ coef)
        active = design[:, free]
        hessian = active.T @ ((weight * p * (1.-p))[:, None] * active)
        coef[free] -= np.linalg.solve(hessian + ridge * np.eye(free.sum()), gradient[free])
        coef[constrained] = np.maximum(0., coef[constrained])
    if not np.isfinite(error) or error > 1.e-7:
        raise ArithmeticError((method, optimum.message, error))
    theta = np.zeros(columns_per_fit)
    theta[enabled] = coef
    if shared:
        theta = np.tile(theta, 2)
    return dict(theta=theta.tolist(), penalty=penalty, gradient=error, binding=int(binding.sum()))


def restore_total(logits, expected):
    """Solve the strictly increasing image sum for the original expected count."""
    target = logit(expected / len(logits))
    shift = brentq(lambda a: expit(logits + a).sum() - expected,
                   target - logits.max() - 1., target - logits.min() + 1., xtol=1.e-14)
    return expit(logits + shift)


def calibrate(z, field, hour, y, early, issued):
    """Learn a monotone rule on early scores and apply it to the frozen issue order."""
    n = len(y)
    earlier = (hour > 24) & (hour < 36)
    labels = y[earlier[:n]]
    score = np.r_[early, issued]
    active = hour > 24
    if len(early) != len(labels) or len(issued) != len(hour) - n:
        raise ValueError('Expected forward scores for all eligible cells')
    info = dict(cells=len(labels), events=int(labels.sum()), fits={})
    if len(np.unique(labels)) < 2:
        return np.repeat(issued[:, None], len(METHODS), axis=1), info
    peer = menu(z[active])[:, 0].clip(.00001, .99999)
    w = weights(field[earlier])
    stop = len(labels)
    forecasts = {}
    for source, methods in ((score, ('common','plain','no_rank','no_score','weak','strong','joint')),
                            (peer, ('peer',))):
        cols = coordinates(source, z[active, 0], field[active], hour[active])
        b, x, h, d = cols[:, stop:]
        if source is score:
            info['separation'] = {}
            for period, blocks in [('calibration', cols[:, :stop]), ('issue', cols[:, stop:])]:
                values = blocks[3]
                info['separation'][period] = np.quantile(values, [0., .25, .5, .75, 1.]).tolist()
        for method in methods:
            fitted = fit(cols[:, :stop], labels, w, method)
            info['fits'][method] = fitted
            a0, b0, c0, a1, b1, c1 = fitted['theta']
            eta = b + (1.-d)*(a0 + b0*x + c0*h) + d*(a1 + b1*x + c1*h)
            forecasts[method] = expit(eta)
            if method == 'joint':
                fixed = np.empty_like(issued)
                for ids in images(field[n:], hour[n:]):
                    fixed[ids] = restore_total(eta[ids], issued[ids].sum())
                forecasts['total'] = fixed
    return np.column_stack([forecasts[k.removeprefix('rank_curve_')] for k in METHODS]), info
