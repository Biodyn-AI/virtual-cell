"""Learn which direct antibody forecasts to trust for a cell using other cohorts only."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from scripts.repeat_percentile_dpt import NAMES
from scripts.repeat_percentile_score import percentile
from scripts.repeat_percentile_two_receivers import PUBLIC

BASE = NAMES + ['cross_matched']
EXPERTS = ['cross_matched', 'context96', 'aligned_raw_rank', 'site_count', 'full_observed',
           'cohort_joint', 'cohort_tabicl_centered', 'cohort_dpt_centered', 'cohort_kernel',
           'cohort_extra_8', 'cohort_boost_6', 'strength']


def local_stats(x, y, query):
    """Describe the distribution of measured ranks near each visible query profile."""
    if (x.shape != (128, 6) or y.shape != x.shape or query.shape != (len(query), 6)
            or len(query) < 2 or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x,y,query))):
        raise ValueError('Require 128 paired examples and six visible counts per query')
    logged = np.log1p(x.astype(float))
    scale = logged.std(0).clip(.15)
    log_weight = -.25*cdist(np.log1p(query.astype(float))/scale, logged/scale, 'sqeuclidean')
    weight = softmax(log_weight, axis=1)
    rank = percentile(y)
    mean = weight @ rank
    spread = np.sqrt(np.maximum(0., weight @ (rank**2) - mean**2))
    # Sum squared probability mass at each distinct count, including self-pairs.
    tie = np.empty_like(mean)
    for j in range(6):
        _, group = np.unique(y[:, j], return_inverse=True)
        mass = weight @ np.eye(group.max()+1)[group]
        tie[:, j] = np.square(mass).sum(1)
    coverage = np.log1p(np.exp(log_weight).sum(1))
    concentration = np.linalg.norm(weight, axis=1)
    return np.stack(np.broadcast_arrays(coverage[:,None], concentration[:,None], mean, spread, tie), axis=2)


def components(predictions, labels, local, *, permutation=None):
    """Combine the unchanged forecast columns with centered cell-dependent deviations."""
    if list(labels) == BASE:
        experts = EXPERTS
    elif list(labels) == PUBLIC:
        experts = ['cohort_tabicl_centered'] + [k for k in PUBLIC if k != 'cohort_tabicl_centered']
    else:
        raise ValueError('Unrecognized direct predictions or model order')
    n = len(local)
    if (predictions.shape != (len(labels), n, 6) or n < 2 or local.shape != (n, 6, 5)
            or not np.isfinite(local).all() or not (predictions.min() >= 0 and predictions.max() <= 1)):
        raise ValueError('Expected aligned direct forecasts and reference features')
    p = predictions.transpose(1,2,0)
    selected = p[:,:, [labels.index(k) for k in experts]]
    mean = selected.mean(2)
    level = 4*(mean-.5)
    scores = np.stack(np.broadcast_arrays(level, abs(level), 10*selected.std(2),
                                           level.std(1, keepdims=True)), axis=2)
    features = np.concatenate([local[:,:,:4], (local[:,:,2]-mean)[:,:,None], local[:,:,4:]], axis=2)
    features -= features.mean(0)
    features /= np.maximum(features.std(0), [.2, .05, .05, .03, .05, .05])
    context = np.concatenate([scores, features], axis=2).clip(-3,3)
    if permutation is not None:
        if permutation.dtype.kind not in 'ui' or not np.array_equal(np.sort(permutation), np.arange(n)):
            raise ValueError('Require a complete permutation of query cells')
        context = context[permutation]
    diff = selected[:,:,1:] - selected[:,:,:1]
    extra = (context[:,:,:,None] * diff[:,:,None,:]).reshape(n,6,-1)
    extra -= extra.mean(0)
    return np.concatenate([p,extra],axis=2)


def products(design, truth, width):
    """The first block's coefficients sum to one, so only those columns subtract truth."""
    if design.shape[:2] != truth.shape or not 1 <= width <= design.shape[2]:
        raise ValueError('Incompatible measurement or base model dimensions')
    residual = design.reshape(-1,design.shape[2]).copy()
    residual[:,:width] -= truth.reshape(-1,1)
    return residual.T @ residual / len(residual)


def fit(history, receiving, width, *, keep=None):
    """Minimize the balanced quadratic after excluding the receiving laboratory."""
    if receiving not in history or len(history)<3:
        raise ValueError('Specify a recipient and at least two source cohorts')
    gram = np.mean([g for k,g in history.items() if k != receiving], axis=0)
    n = len(gram)
    if gram.shape != (n,n) or not np.isfinite(gram).all() or not 1 <= width <= n:
        raise ValueError('Require finite square source matrices and a valid base width')
    if keep is None:
        keep = np.arange(n)
    if not np.array_equal(keep[:width], np.arange(width)) or len(np.unique(keep)) != len(keep):
        raise ValueError('The retained features must begin with the full direct model block')
    penalty = np.where(keep < width, 1.e-6, 1.e-4)
    direction = np.linalg.solve(gram[np.ix_(keep,keep)]+np.diag(penalty), (keep < width).astype(float))
    out = np.zeros(n)
    out[keep] = direction / direction[:width].sum()
    return out
