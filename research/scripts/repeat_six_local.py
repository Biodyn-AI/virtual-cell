"""Calibrate within-person pattern predictions on four held reference groups."""
from itertools import combinations

import numpy as np

from scripts import repeat_pattern_issue as issue
from scripts.repeat_pattern_baselines import simplex
from scripts.repeat_pattern_target import BITS, codes, product, thresholds


TERMS = ('identity', 'confidence', 'mean')
SCALES = np.array([.35, .10, .15])


def directions(p, queries, observed):
    """Probability-scale directions with zero sum across all 64 possible outcomes."""
    average = queries.mean(0)
    empirical = np.bincount(observed, minlength=64)/len(observed)
    logp = np.log(p.clip(1e-300))
    slope = p * (logp - (p*logp).sum(1, keepdims=True))
    return np.stack((p-average, slope, np.broadcast_to(empirical-average, p.shape)))


def coefficients(terms, residual):
    flat = terms.reshape(3, -1)
    matrix = flat @ flat.T + np.diag(1 / (64*SCALES**2))
    rhs = flat @ residual.ravel()
    fits = {}
    for size in (1, 2, 3):
        for active in combinations(range(3), size):
            beta = np.zeros(3)
            beta[list(active)] = np.linalg.solve(matrix[np.ix_(active, active)], rhs[list(active)])
            fits['_'.join(TERMS[i] for i in active)] = beta
    return fits


def base(state, x, y, query, cut):
    models, teachers = state
    ref, future = issue.arrays(dict(x=x, y=y, query=query))
    field = issue.predict(models['integrated'], teachers, ref, future, cut)
    return (field['pattern'] + field['direct_pattern'])/2


def calibrate(state, sample):
    x, y, query = (sample[k] for k in ('x', 'y', 'query'))
    if (x.shape != (128, 7) or query.shape != (768, 7) or x[:, 4].any() or query[:, 4].any()):
        raise ValueError('Require masked CD69 and the paired 128/768 block')
    cut = thresholds(y)
    observed = codes(y, cut)
    terms = np.empty((3, 128, 64))
    residual = np.empty((128, 64))
    for group in range(4):
        # The next 32 references occur twice. The held block occurs only as queries.
        order = np.roll(np.arange(128), -32*group)
        held, keep = order[:32], order[32:]
        train = np.r_[keep, keep[:32]]
        p = base(state, x[train], y[train], np.vstack((query, x[held])), cut)
        terms[:, held] = directions(p[768:], p[:768], observed[keep])
        residual[held] = np.eye(64)[observed[held]]-p[768:]
    return coefficients(terms, residual)


def correct(p, observed, fits):
    terms = directions(p, p, observed)
    return {k: simplex(p + np.einsum('a,aij->ij', beta, terms)) for k, beta in fits.items()}


def additions(state, sample, previous):
    fits = calibrate(state, sample)
    p = (previous['integrated_pattern']+previous['integrated_direct_pattern'])/2
    observed = codes(sample['y'], thresholds(sample['y']))
    field = correct(p, observed, fits)
    joint = field.pop('identity_confidence_mean')
    return dict(starting=p, **field, local_product=product((joint @ BITS).clip(0, 1)), local=joint), fits
