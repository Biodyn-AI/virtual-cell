"""Calibrate rank and count predictors without fitting on the receiving cohort."""
import numpy as np
from scipy.stats import rankdata


PENALTIES = (np.inf, .1, .01, .001, .0001, .00001)


def directions(bank):
    direct = (bank['many_mix'] + bank['many_direct'] + bank['many_ordinal'])/3
    count = (bank['count_starting_short'] + bank['count_contextual'] + bank['count_distilled'])/3
    return np.stack((direct, count, bank['paired'], bank['sorted']), axis=-1)


def describe(x, y, query, forecasts):
    """Reference, visible-query and forecast summaries for a single participant."""
    if (x.shape != (16, 6) or y.shape != x.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or forecasts.shape != (*query.shape, 4)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y, query))
            or not (forecasts.min() >= 0 and forecasts.max() <= 1)):
        raise ValueError('Require sixteen pairs, queries and four matched forecasts')
    log = np.log1p(y.astype(float))
    ranks = (rankdata(y, axis=0)-.5)/16
    total = (rankdata(x.sum(1))-.5)/16
    scale = total.std()*ranks.std(0)
    covariance = (total-.5) @ (ranks-.5)/16
    correlation = np.divide(covariance, scale, out=np.zeros(6), where=scale > 0)
    visible = np.log1p(query.sum(1))
    common = np.tile([(query > 0).mean(), visible.mean(), visible.std()], (6, 1))
    gap = forecasts[..., [0, 2, 3]] - forecasts[..., 1:2]
    return np.column_stack(((y > 0).mean(0), log.mean(0), log.std(0), ranks.std(0),
                            correlation, common, forecasts.std(0), np.sqrt((gap**2).mean(0))))


def moments(p, start, target):
    """Mean products within each specimen and marker for the exact squared loss."""
    if (p.ndim != 4 or p.shape[:3] != start.shape or start.shape != target.shape
            or start.shape[2] != 6 or not start.size):
        raise ValueError('Expected matched specimen by cell by marker arrays')
    delta = p-.5
    return (np.einsum('bnmi,bnmj->bmij', delta, delta)/p.shape[1],
            np.einsum('bnmi,bnm->bmi', delta, target-start)/p.shape[1])


def _design(rule, z):
    columns = [np.ones((len(z), 6, 1))]
    if rule['mode'] != 'common':
        columns.append(np.broadcast_to(np.eye(6), (len(z), 6, 6)))
    if rule['mode'] in ('reference', 'visible'):
        scaled = (z-rule['mean'])/rule['std']
        if rule['mode'] == 'visible':
            scaled = scaled[..., 5:]
        columns.append(scaled.clip(-3, 3)/3)
    return np.concatenate(columns, axis=2)


def fit(gram, rhs, z, sites, mode, penalty):
    """Ridge on mean errors, with each training site receiving equal mass."""
    if (mode not in ('common', 'marker', 'visible', 'reference') or penalty <= 0
            or z.shape != (len(sites), 6, 15) or not np.isfinite(z).all() or not len(z)
            or rhs.shape[:2] != z.shape[:2] or gram.shape != (*rhs.shape, rhs.shape[-1])):
        raise ValueError('Invalid calibration mode or training set')
    unique, index, sizes = np.unique(sites, return_inverse=True, return_counts=True)
    weight = 1/(len(unique)*sizes[index, None, None]*6)
    mean = (weight*z).sum((0, 1))
    std = np.sqrt((weight*(z-mean)**2).sum((0, 1)))
    rule = dict(mode=mode, penalty=penalty, mean=mean, std=np.where(std > 1e-10, std, 1.))
    h = _design(rule, z)
    beta = np.zeros((h.shape[2], rhs.shape[2]))
    if np.isfinite(penalty):
        # Each feature is a product of a summary and a forecast deviation.
        lhs = np.einsum('bmk,bml,bmij->kilj', weight*h, h, gram, optimize=True)
        answer = np.einsum('bmk,bmi->ki', weight*h, rhs)
        system = lhs.reshape(beta.size, beta.size) + penalty*np.eye(beta.size)
        beta[:] = np.linalg.solve(system, answer.ravel()).reshape(beta.shape)
    return dict(rule, beta=beta)


def apply(rule, p, start, z, *, clip=True):
    weights = _design(rule, z) @ rule['beta']
    pred = start + np.einsum('bmi,bnmi->bnm', weights, p-.5)
    return pred.clip(0, 1) if clip else pred


def select(gram, rhs, z, sites, mode):
    """Omit entire training studies for tuning, with no external test rows."""
    keys = np.unique(sites)
    if len(keys) < 2:
        raise ValueError('Need more than one study for inner validation')
    errors = dict.fromkeys(PENALTIES, 0.)
    for key in keys:
        test = sites == key
        learn = ~test
        for penalty in PENALTIES:
            rule = fit(gram[learn], rhs[learn], z[learn], sites[learn], mode, penalty)
            w = _design(rule, z[test]) @ rule['beta']
            # Excess error over the same initial midpoint before clipping.
            excess = np.einsum('bmi,bmij,bmj->bm', w, gram[test], w)-2*(w*rhs[test]).sum(-1)
            errors[penalty] += float(excess.mean()/len(keys))
    return fit(gram, rhs, z, sites, mode, min(errors, key=errors.get)), errors
