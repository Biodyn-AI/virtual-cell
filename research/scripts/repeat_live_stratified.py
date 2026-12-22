"""Condition on early split counts to learn risk differences within each image."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scripts.repeat_live_mass import frames, average
from scripts.repeat_live_odds import inputs

METHODS = tuple('stratified_' + k for k in (
    'offset', 'weak', 'strong', 'no_birth', 'additive', 'no_offset',
    'equal', 'ranked', 'unshifted', 'previous', 'joint'))


def _prefix(scores, m):
    """Log weights of all subsets of size j drawn strictly before each column."""
    levels = [np.zeros_like(scores)]
    for _ in range(m - 1):
        previous = levels[-1][:, :-1] + scores[:, :-1]
        levels.append(np.pad(np.logaddexp.accumulate(previous, axis=1),
                             ((0, 0), (1, 0)), constant_values=-np.inf))
    return np.stack(levels)


def conditional(group, events, weight):
    # Batch images with the same positive count. Padding is never eligible.
    sizes = np.bincount(group)
    counts = np.bincount(group, events).astype(int)
    rows = np.split(np.argsort(group, kind='stable'), np.cumsum(sizes)[:-1])
    batches = []
    for m in np.unique(counts[(counts > 0) & (counts < sizes)]):
        ids = np.flatnonzero((counts == m) & (sizes > m))
        idx = np.full((len(ids), sizes[ids].max()), -1)
        for k, image in enumerate(ids):
            idx[k, :sizes[image]] = rows[image]
        valid = idx >= 0
        batches.append((m, weight[ids], idx, valid, valid & events[idx].astype(bool)))

    def evaluate(score):
        loss = 0.
        grad = np.zeros(len(score))
        for m, w, idx, valid, observed in batches:
            x = np.where(valid, score[idx], -np.inf)
            x -= x.max(1, keepdims=True)
            left = _prefix(x, m)
            # Classify subsets by their final selected cell to count each once.
            log_z = np.logaddexp.reduce(left[-1] + x, axis=1)
            loss += w @ (log_z - np.where(observed, x, 0.).sum(1))
            right = _prefix(x[:, ::-1], m)[::-1, :, ::-1]
            # For inclusion, sum over all ways to place m-1 other events
            # before and after the cell. The derivative is the marginal minus y.
            included = x + np.logaddexp.reduce(left + right, axis=0)
            marginal = np.exp(included - log_z[:, None])
            grad[idx[valid]] = ((marginal - observed) * w[:, None])[valid]
        return loss, grad

    return evaluate


def calibrate(score, g, rate):
    """Keep the supplied expected number of splits in each query image."""
    base = logit(rate)
    lo, hi = base - score.max(), base - score.min()
    for _ in range(60):
        mid = (lo + hi) / 2
        under = average(expit(score + mid[g]), g) < rate
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    q = expit(score + hi[g])
    check = np.empty_like(q)
    sizes = np.bincount(g)
    rows = np.split(np.argsort(g, kind='stable'), np.cumsum(sizes)[:-1])
    for ids, target in zip(rows, rate, strict=True):
        if target == 0. or target == 1.:
            check[ids] = target
            continue
        x = score[ids]
        # Independent scalar inversion using a bracket for this image alone.
        bound = np.max(abs(x)) + abs(logit(target)) + 2.
        offset = brentq(lambda a: expit(x + a).mean() - target, -bound, bound, xtol=1e-14)
        check[ids] = expit(x + offset)
    gap = max(abs(q - check).max(), abs(np.bincount(g, q) - sizes * rate).max())
    if gap > 1e-10:
        raise ArithmeticError('Image average or logit shift mismatch')
    return q, float(gap)


def forecasts(z, birth, hours, field, y, old):
    n = len(y)
    if (z.shape != (len(hours), 6) or any(v.shape != hours.shape for v in (birth, field))
            or old.shape != (len(hours) - n, 2) or not np.isin(birth, [0, 1]).all()
            or any(not 0 <= v.min() <= v.max() <= 1 for v in (z, old))
            or y.shape != (n,) or not np.isin(y, [0, 1]).all()
            or not np.array_equal(np.unique(hours[:n]), np.arange(24, 36, 2))
            or not np.array_equal(np.unique(hours[n:]), np.arange(36, 48, 2))):
        raise ValueError('Require aligned probabilities and completed early labels only')
    g = frames(field[:n], hours[:n])
    _, indices, size = np.unique(field[:n], return_inverse=True, return_counts=True)
    wt = average(size.mean() / size[indices], g)
    loss = conditional(g, y, wt)
    equal = conditional(g, y, np.ones_like(wt))
    logits = logit(z.clip(1e-5, .99999))
    differences = logits[:, 2:] - logits[:, :1]
    x = np.column_stack((differences, birth, differences * birth[:, None]))
    peer = y.sum() / (y.sum() + 32.)
    base = z[:, 3] * (1. - peer) + inputs(z)[:, 4] * peer
    offset = logit(base.clip(1e-5, .99999))
    weights, gaps, errors = {}, [], []

    def fit(key, penalty=32., cols=slice(None), start=offset, criterion=loss):
        design = x[:, cols]
        train = design[:n]

        def objective(coef):
            value, grad = criterion(start[:n] + train @ coef)
            return value + .5 * penalty * (coef @ coef), train.T @ grad + penalty * coef

        zero = np.zeros(train.shape[1])
        first = minimize(objective, zero, jac=True, method='BFGS', options={'gtol': 1e-7})
        check = minimize(objective, zero, jac=True, method='L-BFGS-B',
                         options={'gtol': 1e-8, 'ftol': 1e-15, 'maxls': 60})
        gap = abs(first.fun - check.fun)
        # Strong convexity bounds the objective error by the squared gradient
        # norm divided by twice the penalty, even if a line search stalls.
        bound = np.dot(first.jac, first.jac) / (2 * penalty)
        if not (gap < 1e-6 and bound < 1e-6):
            raise ArithmeticError((key, first.message, check.message, gap, bound))
        weights[key] = first.x.tolist()
        gaps.append(float(max(bound, gap)))
        return start[n:] + design[n:] @ first.x

    query = frames(field[n:], hours[n:])
    target = average(old[:, 0], query)

    def allocate(score, rate=target):
        p, gap = calibrate(score, query, rate)
        errors.append(gap)
        return p

    joint = fit('joint')
    scores = [offset[n:], fit('weak', 8.), fit('strong', 128.),
              fit('no_birth', cols=slice(4)), fit('additive', cols=slice(5)),
              fit('no_offset', start=np.zeros_like(offset)), fit('equal', criterion=equal),
              fit('ranked', cols=[1])]
    predictions = [allocate(score) for score in scores]
    predictions.extend([expit(joint), allocate(joint, average(old[:, 1], query)), allocate(joint)])
    return np.column_stack(predictions), dict(weights=weights, maximum_gap=max(gaps),
                                              projection=max(errors), frames=len(target))
