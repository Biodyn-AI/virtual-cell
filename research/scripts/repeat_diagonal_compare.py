"""Paired error comparisons for a single missing response on each dose curve."""
from itertools import combinations
import numpy as np


def field(names, predicted):
    if len(set(names)) != len(names) or len(predicted) != len(names) or not np.isfinite(predicted).all():
        raise ValueError('Require unique method names and finite estimates')
    i, j = np.triu_indices(len(names)-1, 1)
    labels = list(names[:-1])
    parts = [predicted[:-1]]
    for w, prefix in ((.5, ''), (.25, '25:'), (.75, '75:')):
        labels.extend(prefix+a+'+'+b for a, b in combinations(names[:-1], 2))
        parts.append(w*predicted[i]+(1-w)*predicted[j])
    return labels+[names[-1]], np.vstack([*parts, predicted[-1]])


def weights(groups, omit=None):
    """Average available matrices within pair, then average the remaining pairs."""
    _, ix = np.unique(groups['pair'], return_inverse=True)
    mask = np.ones(len(ix)) if omit is None else (groups[omit[0]] != omit[1]).astype(float)
    if not mask.sum():
        raise ValueError('Empty panel')
    w = mask/np.maximum(np.bincount(ix, weights=mask)[ix], 1)
    return w/w.sum()


def resample(groups, draws, seed, pair_only):
    """Crossed cluster multiplicities, with pair mass independent of pair size."""
    rng = np.random.default_rng(seed)
    n = len(groups['pair'])
    keys, ix = np.unique(groups['pair'], return_inverse=True)
    order = np.argsort(ix)
    starts = np.r_[0, np.cumsum(np.bincount(ix))[:-1]]
    blocks = {}
    for key in ('pair', 'line', 'plate'):
        if (pair_only and key != 'pair') or key not in groups:
            continue
        levels, codes = np.unique(groups[key], return_inverse=True)
        if key == 'plate' and (levels == '').all():
            continue
        if (levels == '').any():
            raise ValueError('Partly observed plate or cluster')
        count = len(levels)
        blocks[key] = (codes, rng.multinomial(count, np.full(count, 1/count), size=draws))
    out = np.empty((draws, n))
    for k in range(0, draws, 512):
        sl = slice(k, min(k+512, draws))
        chunk = out[sl]
        chunk.fill(1.)
        for key, (code, matrix) in blocks.items():
            if key != 'pair':
                chunk *= matrix[sl][:, code]
        totals = np.add.reduceat(chunk[:, order], starts, axis=1)
        chunk *= (blocks['pair'][1][sl]/totals.clip(1))[:, ix]
    valid = out.sum(1)>0
    if not valid.any():
        raise ValueError('No informative resamples')
    kept = out[valid]
    return kept/kept.sum(1, keepdims=True)


def _intervals(values):
    limits = np.quantile(values, [.025, .975, .0125, .9875, .003125, .996875])
    return {'interval'+k: limits[i:i+2].tolist() for i,k in ((0,'95'), (2,'97_5'), (4,'99_375'))}


def compare(groups, errors, names, subsets, draws, pair_only=False):
    """Reselect the most accurate eligible competitor separately for every comparison."""
    if errors.shape != (len(names), len(groups['pair'])) or not np.isfinite(errors).all() or errors.min()<0:
        raise ValueError('Invalid absolute errors')
    point = errors @ weights(groups)
    index = {k:i for i,k in enumerate(names[:-1])}
    cols = {k:np.array([index[v] for v in methods]) for k,methods in subsets.items()}
    leave = [(k,v) for k,labels in groups.items() if len(np.unique(labels))>1 for v in np.unique(labels)]
    excluded = np.stack([weights(groups, item) for item in leave]) @ errors.T
    samples = resample(groups, draws, 357, pair_only)
    best = {k: np.empty(len(samples)) for k in subsets}
    trial = samples @ errors[-1]
    transposed = np.ascontiguousarray(errors.T)
    for k in range(0, len(samples), 512):
        sl = slice(k, k+512)
        means = samples[sl] @ transposed
        for key, ix in cols.items():
            best[key][sl] = means[:, ix].min(1)
    reports = {}
    for key, ix in cols.items():
        winner = ix[point[ix].argmin()]
        gain = point[winner]-point[-1]
        absolute = best[key]-trial
        if not np.all(best[key] > 0):
            raise ValueError('Cannot form a percentage against zero loss')
        relative = 100*absolute/best[key]
        lower = _intervals(relative)['interval97_5'][0]
        percent = 100*gain/point[winner]
        deleted = ix[excluded[:, ix].argmin(1)]
        omissions = [dict(group=k, level=str(v), winner=names[w],
                          gain=float(excluded[j,w]-excluded[j,-1])) for j,((k,v),w) in enumerate(zip(leave, deleted))]
        serial = .05/(357*358)
        reports[key] = dict(seed=357, requested=draws, usable=len(samples), competitors=len(ix),
            loss=float(point[-1]), rival_loss=float(point[winner]), winner=names[winner],
            rank=int(1+np.sum(point[ix]<point[-1])), gain=float(gain), percent=float(percent),
            **_intervals(absolute), percent_uncertainty=_intervals(relative),
            margins={str(m):dict(point=bool(percent>m), lower=bool(lower>m)) for m in (0,2,5)},
            omissions=omissions, sequence_level=serial, expected_tail_draws=serial*len(samples),
            support_lower=float((errors[ix]-errors[-1]).min()), min_observed_draw=float(absolute.min()))
    return reports


def assignment(predicted, actual, groups, seed):
    """Mean loss over all possible row assignments and a finite randomization check."""
    w = weights(groups)
    current = w @ np.abs(predicted-actual)
    expected = w @ np.abs(actual[:, None]-predicted[None, :]).mean(1)
    rng = np.random.default_rng(seed)
    sampled = np.array([w @ np.abs(rng.permutation(predicted)-actual) for _ in range(1000)])
    return dict(observed=float(current), expected=float(expected), gain=float(expected-current),
                p=float((1+np.sum(sampled <= current+1.e-12))/1001))
