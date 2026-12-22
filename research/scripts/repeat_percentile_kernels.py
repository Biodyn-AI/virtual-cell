"""Learn which reference-cell differences transfer to a person's unmeasured cells."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def smooth(kernel, values, penalty):
    """Fit an unpenalized intercept on the 128 references and center over queries."""
    centered = kernel-kernel[:128].mean(0)
    centered -= centered.mean(1, keepdims=True)
    coef = np.linalg.solve(centered[:128] + penalty*np.eye(128), values-values.mean(0))
    update = centered[128:] @ coef
    return update-update.mean(0)


def effects(ref, query, y, direct, count):
    """Use only the six measured channels, reference counts and out-of-fold predictions."""
    if (ref.shape != (128, 6) or y.shape != ref.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(a.dtype.kind not in 'ui' or a.min() < 0 for a in (ref, query, y))
            or any(t.shape != (128+len(query), 6) or not (t.min() >= 0 and t.max() <= 1)
                   for t in (direct, count))):
        raise ValueError('Require 128 pairs and matching reference and query estimates')
    visible = np.vstack((ref, query))
    log = np.log1p(visible.astype(float))
    z = (log-log[:128].mean(0))/log[:128].std(0).clip(.15)
    ranks = (rankdata(visible, axis=0)-.5)/len(visible)
    depth = np.log1p(visible.sum(1))[:, None]
    # The relative profile emphasizes composition. Depth alone tests total recovery.
    features = ((z, 12.), (ranks, 1.), (log-log.mean(1, keepdims=True), 4.),
                (depth, .5), (direct, .24), (count, .24))
    target = (rankdata(y, axis=0)-.5)/128
    answers = np.column_stack((target, target-direct[:128], target-count[:128]))
    updates = []
    for features_i, width in features:
        kernel = np.exp(-cdist(features_i, features_i[:128], 'sqeuclidean')/width)
        for penalty in (1., 16.):
            updates.extend(np.split(smooth(kernel, answers, penalty), 3, axis=1))
    return np.stack(updates)


def fit(gram, *, active=tuple(range(36)), penalty=1.e-5):
    """Constrain the 40 base weights to sum to one. Updates have zero mean."""
    if (gram.shape != (76, 76) or not np.isfinite(gram).all()
            or len(set(active)) != len(active) or not set(active) <= set(range(36))
            or not 0 < penalty < np.inf):
        raise ValueError('Invalid training products or correction indices')
    idx = np.r_[np.arange(40), 40 + np.array(active, dtype=int)]
    diag = np.r_[np.full(40, 1.e-6), np.full(len(active), penalty)]
    constraint = np.r_[np.ones(40), np.zeros(len(active))]
    reduced = np.linalg.solve(gram[np.ix_(idx, idx)]+np.diag(diag), constraint)
    weights = np.zeros(76)
    weights[idx] = reduced/reduced[:40].sum()
    return weights


def predict(base, updates, weights):
    """A single learned combination shared across all markers for one person."""
    if (base.ndim != 3 or base.shape[0] != 40 or base.shape[2] != 6
            or updates.shape != (36, *base.shape[1:]) or weights.shape != (76,)
            or abs(weights[:40].sum()-1.) > 1.e-9 or not np.isfinite(weights).all()):
        raise ValueError('Expected 40 base forecasts and 36 reference corrections')
    initial = np.einsum('i,ijk->jk', weights[:40], base)
    delta = np.einsum('i,ijk->jk', weights[40:], updates)
    return (initial+delta).clip(0, 1)
