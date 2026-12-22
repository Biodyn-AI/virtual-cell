"""Reassign two-hour split risk while preserving its image mean and variance."""
import numpy as np
from scipy.stats import rankdata

from scripts import repeat_live_beta as beta
from scripts.repeat_live_mass import frames, project

METHODS = tuple('radius_' + k for k in (
    'shape', 'motion', 'context', 'combined', 'weak', 'strong', 'unweighted',
    'rotated', 'sort', 'mean', 'joint'))
SHAPE = [13, 14, 17, 18, 19, 20, 21, 22, 26, 27]
MOTION = [23, 24, 25, 28, 29]
CONTEXT = [1, 2, 6, 12]


def _images(g):
    return np.split(np.argsort(g, kind='stable'), np.cumsum(np.bincount(g))[:-1])


def midranks(x, g):
    output = np.empty(x.shape, float)
    for ids in _images(g):
        output[ids] = 2 * (rankdata(x[ids], axis=0) - .5) / len(ids) - 1
    return output


def _allocate(b, scores):
    """Sweep the scale of box-constrained scores from zero to target norm.

    On each segment the free coordinates form a centered line. Only the
    lowest or highest free score can reach a boundary first. Once reached,
    that coordinate stays there as the remaining line gets steeper.
    """
    if np.ptp(b) == 0.:
        return b, 0., False
    order = np.argsort(scores)
    s = scores[order]
    total = b.sum()
    square = b @ b
    low, high = 0, len(b)
    while high > low:
        free = s[low:high]
        fixed = len(b) - high
        mean = (total - fixed) / len(free)
        center = free.mean()
        delta = free - center
        energy = square - fixed - len(free) * mean**2
        if energy < -1e-10:
            raise ArithmeticError('Unreachable remaining variance')
        if np.ptp(free) == 0.:
            if energy > 1e-13:
                return b, 0., True
            q = np.clip(np.r_[np.zeros(low), np.full(len(free), mean), np.ones(fixed)], 0., 1.)
            # A flat block maximizes alignment once all strict extremes
            # are saturated. It need not have a unique scale.
            if low and s[low-1] == s[low] and mean > 1e-12:
                return b, 0., True
            if fixed and s[high] == s[high-1] and mean < 1-1e-12:
                return b, 0., True
            break
        scale = np.sqrt(max(0., energy) / (delta @ delta))
        left = mean / -delta[0]
        right = (1-mean) / delta[-1]
        if scale <= min(left, right) + 1e-13:
            q = np.clip(mean + scale * (s - center), 0., 1.)
            break
        if left <= right:
            low += 1
        else:
            high -= 1
    else:
        raise ArithmeticError('No free cell')
    out = np.empty_like(b)
    out[order] = q
    gap = max(abs(out.sum() - total), abs(out @ out - square), scores @ (b - out))
    if not gap < 1e-10:
        raise ArithmeticError('Spread or orientation changed')
    return out, gap, False


def preserve_spread(b, scores, g):
    q = np.empty_like(b, dtype=float)
    worst, count = 0., 0
    for ids in _images(g):
        q[ids], gap, fallback = _allocate(b[ids], scores[ids])
        count += int(fallback)
        worst = max(worst, gap)
    return q, float(worst), count


def _center(x, g):
    sums = np.zeros((g.max() + 1, x.shape[1]))
    np.add.at(sums, g, x)
    return x - (sums / np.bincount(g)[:, None])[g]


def forecasts(z, x, field, ix, y, b):
    n = len(y)
    if (x.shape != (len(z), 30) or z.shape != (len(x), 6)
            or any(t.shape != (len(x),) for t in (field, ix))
            or b.shape != (len(x) - n,) or y.shape != (n,)
            or not np.isin(y, [0, 1]).all() or not np.isin(x[:, 2], [0, 1]).all()
            or not np.isfinite(x).all() or any(not 0 <= t.min() <= t.max() <= 1 for t in (z, b))
            or not np.array_equal(np.unique(x[:n, 0]), np.arange(24, 36, 2))
            or not np.array_equal(np.unique(x[n:, 0]), np.arange(36, 48, 2))):
        raise ValueError('Require signed cellular inputs and completed early labels only')
    g = frames(field, x[:, 0])
    young = frames(field[:n], x[:n, 0])
    held = frames(field[n:], x[n:, 0])
    birth = x[:, 2].astype(int)
    training = z[:n], birth[:n], field[:n], y
    early, folds, gap = beta.crossfit(*training)
    later, other_gap = beta.mixture(*training, z[n:], birth[n:])
    probability = np.r_[early, later]
    features = midranks(x[:, SHAPE + MOTION + CONTEXT], g)
    design = _center(features * (probability * (1 - probability))[:, None], g)
    residual = _center((y - early)[:, None], young).ravel()
    _, rec, size = np.unique(field[:n], return_inverse=True, return_counts=True)
    wt = size.mean() / size[rec]
    weights, fallback = {}, {}
    errors, projection = [], []

    def learn(key, cols=slice(15), lam=1., matrix=design):
        train = matrix[:n, cols]
        gram = train.T @ (wt[:, None] * train) + lam * np.eye(train.shape[1])
        rhs = train.T @ (wt * residual)
        coef = np.linalg.solve(gram, rhs)
        # Least squares with explicit penalty rows checks the normal equations.
        root = np.sqrt(wt)
        augmented = np.vstack((train * root[:, None], np.sqrt(lam) * np.eye(len(coef))))
        ref = np.linalg.lstsq(augmented, np.r_[root * residual, np.zeros(len(coef))], rcond=None)[0]
        errors.append(float(max(abs(gram @ coef - rhs).max(), abs(ref - coef).max())))
        weights[key] = coef.tolist()
        return matrix[n:, cols] @ coef

    def assign(key, change):
        q, err, count = preserve_spread(b, b + change, held)
        projection.append(err)
        fallback[key] = count
        return q

    correction = learn('joint')
    rotated = np.empty_like(b)
    ordered = np.empty_like(b)
    for ids in _images(held):
        keys = ix[n:][ids]
        if len(np.unique(keys)) != len(keys):
            raise ValueError('Index not unique in image')
        sort = ids[np.argsort(keys)]
        rotated[sort] = np.roll(correction[sort], 1)
        rank = np.lexsort((keys, b[ids], b[ids] + correction[ids]))
        ordered[ids[rank]] = np.sort(b[ids])
    rate = np.bincount(held, b) / np.bincount(held)
    mean, delta = project((b + correction).clip(0, 1), held, rate)
    projection.append(delta)
    candidates = [
        assign('shape', learn('shape', slice(10))),
        assign('motion', learn('motion', slice(10, 15))),
        assign('context', learn('context', slice(15, 19))),
        assign('combined', learn('combined', slice(19))),
        assign('weak', learn('weak', lam=.25)),
        assign('strong', learn('strong', lam=4.)),
        assign('unweighted', learn('unweighted', matrix=features)),
        assign('rotated', rotated), ordered, mean, assign('joint', correction)]
    if not max(errors) < 1e-8:
        raise ArithmeticError('Ridge certificates disagree')
    return np.column_stack(candidates), dict(weights=weights, maximum_gap=max(errors),
        calibration_gap=max(gap, other_gap), frames=len(rate), projection=max(projection),
        fallback=fallback, folds=int(folds.max() + 1), previous=later)
