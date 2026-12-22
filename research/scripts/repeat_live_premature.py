"""Retrospective Brier limits for warnings one decision ahead of a recorded split."""
from itertools import combinations

import numpy as np
from scipy.special import expit

from scripts import repeat_live_offset as offset

GROUPS = ('immediate', 'premature', 'interruption', 'later_interruption', 'continuing',
          'unlinked', 'final_negative')
ENDPOINTS = ('all', 'resolved', 'through32', 'strict')
summarize = offset.summarize


def classify(hour, field, lag, previous):
    """Use future links only to label the diagnostic. Each row belongs to one group."""
    if (hour.ndim != 1 or any(v.shape != hour.shape for v in (field, lag, previous))
            or previous.dtype.kind != 'i' or not np.isin(hour, np.arange(24, 36, 2)).all()
            or np.any((previous < -1) | (previous >= len(hour)))):
        raise ValueError('Expected aligned training rows and valid predecessor indices')
    later = np.flatnonzero(previous >= 0)
    earlier = previous[later]
    if (len(np.unique(earlier)) != len(earlier) or np.any(field[earlier] != field[later])
            or np.any(hour[earlier] + 2 != hour[later]) or np.any(lag[earlier] != 0)):
        raise ValueError('Cannot cross a split, interruption, clock gap or recording')
    groups = np.full(len(hour), GROUPS.index('unlinked'))
    groups[hour == 34] = GROUPS.index('final_negative')
    groups[lag < 0] = GROUPS.index('interruption')
    groups[lag > 0] = GROUPS.index('immediate')
    delayed = lag[later] > 0
    groups[earlier[delayed]] = GROUPS.index('premature')
    groups[earlier[lag[later] < 0]] = GROUPS.index('later_interruption')
    groups[earlier[lag[later] == 0]] = GROUPS.index('continuing')
    return groups, earlier[delayed], later[delayed]


def changes(p, event, first, second, keep):
    """Exact label-aware limits. Preserve the sum on each eligible pair for move."""
    erase, exchange, move = p.copy(), p.copy(), p.copy()
    erase[first] = 0.
    paired = keep[first] & keep[second]
    i, j = first[paired], second[paired]
    exchange[i], exchange[j] = np.minimum(p[i], p[j]), np.maximum(p[i], p[j])
    total = p[i] + p[j]
    move[i], move[j] = np.maximum(0., total-1.), np.minimum(1., total)
    return dict(base=p, erase=erase, exchange=exchange, move=move, events=np.where(event, 1., p))


def bank(z):
    """The six probability columns and all 15 distinct equal pairs in fixed order."""
    names = ['pilot', 'recent_rate', 'ranked_depth7', 'intact_pool', 'mean', 'half_rate']
    base = expit(offset.design(z)[0])
    singles = np.column_stack((z, z[:, 2:].mean(1), base))
    pairs = list(combinations(range(6), 2))
    labels = [names[i]+'+'+names[j] for i, j in pairs]
    estimates = [(singles[:, i]+singles[:, j])/2 for i, j in pairs]
    return names+labels, np.column_stack([singles, *estimates])


def average(values, field):
    """One mean per recording, ordered by recording key."""
    _, inverse, counts = np.unique(field, return_inverse=True, return_counts=True)
    total = np.zeros((len(counts), values.shape[1]))
    np.add.at(total, inverse, values)
    return total/counts[:, None]


def samples(n):
    if n <= 7:
        return offset.samples(n)
    rng = np.random.default_rng(532)
    return rng.multinomial(n, [1/n]*n, 16384)/n, None


def proceed(rows, method):
    """A positive budget justifies testing a predictor, never adopting the oracle."""
    for site in ('Clemson20', 'Granada'):
        full = rows[site, 'all', method, 'field']
        if (full['gain_pct'] is None or full['gain_pct'] < .25
                or full['low975'] <= 0 or full['min_gain'] <= 0):
            return False
        if any(rows[site, k, method, 'field']['gain'] <= 0 for k in ENDPOINTS[1:]):
            return False
    return True
