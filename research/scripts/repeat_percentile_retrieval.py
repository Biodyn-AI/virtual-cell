"""Calibrate neural rank predictions with reference errors from other participants."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts.repeat_percentile_score import percentile


def crossfit(x, y, predict, rng):
    """Average out-of-fold predictions and errors without ranking across folds."""
    if x.shape != (128, 6) or y.shape != x.shape:
        raise ValueError('Require 128 paired examples with six visible and six hidden markers')
    rank = np.zeros_like(y, dtype=float)
    residual = np.zeros_like(rank)
    for _ in range(4):
        for query in rng.permutation(128).reshape(4, 32):
            ref = np.ones(128, dtype=bool)
            ref[query] = False
            forecast = predict(x[ref], y[ref], x[query])
            if forecast.shape != (32, 6) or not (forecast.min() >= 0 and forecast.max() <= 1):
                raise ValueError('Expected six finite ranks per held example')
            rank[query] += forecast/4
            residual[query] += (percentile(y[query])-forecast)/4
    return rank, residual


def retrieve(query, person, bank, residual):
    """Weight errors by cell similarity while discounting repeated matches to one donor."""
    if (bank.ndim != 3 or len(bank) < 2 or not 0 <= person < len(bank)
            or not bank.shape[1] or bank.shape[2] != 24 or query.shape != (len(query), 24)
            or not len(query) or residual.ndim != 3 or residual.shape[:2] != bank.shape[:2]):
        raise ValueError('Require a query and aligned examples from at least two people')
    others = np.arange(len(bank)) != person
    keys = bank[others].reshape(-1, 24)
    values = residual[others].reshape(len(keys), -1)
    distance = cdist(query, keys, 'sqeuclidean')
    # A common factor cancels after dividing by donor mass and normalizing again.
    distance -= distance.min(1, keepdims=True)
    estimates = []
    for scale in (2., 6., 18.):
        weights = np.exp(distance/(-scale))
        grouped = weights.reshape(len(query), len(bank)-1, bank.shape[1])
        grouped /= np.sqrt(grouped.sum(2, keepdims=True).clip(np.finfo(float).tiny))
        estimates.append((weights @ values)/weights.sum(1, keepdims=True))
    return np.hstack(estimates)


def correct(x, residual, queries, prior):
    """Fit the lab-wide ridge correction, removing participant intercepts."""
    if (x.ndim != 3 or x.shape[-1] not in (24, 42) or residual.shape != (*x.shape[:2], 6)
            or len(x) != len(queries) or len(prior) != len(x)):
        raise ValueError('Require one reference block and one query block per participant')
    centered = (x-x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    rhs = centered.T @ residual.reshape(-1, 6)
    w = np.linalg.solve(centered.T @ centered + 64*np.eye(x.shape[-1]), rhs)
    predictions = []
    for q, p in zip(queries, prior, strict=True):
        if q.shape != (len(p), x.shape[-1]) or p.shape != (len(q), 6):
            raise ValueError('Query cells and prior ranks must align')
        updated = p + (q-q.mean(0)) @ w
        predictions.append((updated-updated.mean(0)+.5).clip(0, 1))
    return predictions
