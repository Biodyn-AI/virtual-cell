"""Paired participant comparisons with a separate public rival for each protein."""
from itertools import combinations

import numpy as np


def public_names(names, ranks):
    """Retain the original mix weights within each allowed representation."""
    weights = ('', '25:', '75:') if ranks else ('',)
    entries = []
    for prefix in (('', 'projected/') if ranks else ('',)):
        arms = [prefix + name for name in names]
        entries.extend(arms)
        entries.extend(w + a + '+' + b for w in weights for a, b in combinations(arms, 2))
    return entries


def compare(own, rivals, site_index, repeats=65536):
    """Use one sample of participants for all markers in every paired draw."""
    if (own.ndim != 2 or rivals.ndim != 3 or rivals.shape[:2] != own.shape
            or len(own) < 2 or rivals.size == 0 or repeats < 1
            or not np.isfinite(own).all() or not np.isfinite(rivals).all()
            or own.min() <= 0 or rivals.min() <= 0):
        raise ValueError('Require positive matched participant and marker losses')
    n, markers = own.shape
    # Leading rows represent the original panel and every participant omission.
    sample = np.random.default_rng([585, site_index]).integers(n, size=(repeats, n))
    weights = np.ones((1+n+repeats, n))
    weights[1:n+1] -= np.eye(n)
    weights[n+1:] = 0
    np.add.at(weights[n+1:], (np.arange(repeats)[:, None], sample), 1)
    weights /= weights.sum(axis=1, keepdims=True)

    # Work in blocks to avoid allocating all draws by all competitors at once.
    best = np.empty((len(weights), markers))
    for j in range(markers):
        matrix = np.ascontiguousarray(rivals[:, j])
        for start in range(0, len(weights), 512):
            block = slice(start, start+512)
            best[block, j] = (weights[block] @ matrix).min(axis=1)
    target = weights @ own
    delta = best - target
    # Form the panel percentage from mean losses before taking the ratio.
    absolute = np.column_stack((delta, delta.mean(axis=1)))
    denominator = np.column_stack((best, best.mean(axis=1)))
    effects = np.stack((absolute, 100*absolute/denominator), axis=-1)
    draws = effects[n+1:]
    limits = np.array([np.quantile(draws, (alpha/2, 1-alpha/2), axis=0)
                       for alpha in (.05, .025, .00625, .05/30)])
    per_person = rivals.min(axis=2)
    wins = np.append((own < per_person).sum(axis=0),
                     (own.mean(axis=1) < per_person.mean(axis=1)).sum())
    return dict(points=effects[0], omissions=effects[1:n+1], draws=draws, limits=limits,
                winners=rivals.mean(axis=0).argmin(axis=1), wins=wins)
