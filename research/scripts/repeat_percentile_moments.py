"""Correct discrepancies between reference and predicted antibody associations."""
import numpy as np

from scripts.repeat_percentile_score import percentile


def directions(packets):
    """Compute two personal and two shared corrections, with equal weight per person."""
    if len(packets) < 2:
        raise ValueError('Require a laboratory with at least two people')
    features, moments, differences = [], [], []
    for x, y, query, estimates in packets:
        if (x.shape != (128, 6) or y.shape != x.shape or len(query) < 2
                or estimates.shape != (2, len(query), 6)
                or not (estimates.min() >= 0 and estimates.max() <= 1)):
            raise ValueError('Require 128 pairs and two forecasts on matching queries')
        ref = (percentile(x)-.5)*np.sqrt(12.)
        q = (percentile(query)-.5)*np.sqrt(12.)
        measured = ref.T @ (percentile(y)-.5)/len(ref)
        estimated = q.T @ (estimates-.5)/len(q)
        features.append(q)
        moments.append(q.T @ q/len(q))
        differences.append(measured-estimated)

    def slopes(moment, discrepancy):
        return np.linalg.solve(moment[None]+.25*np.eye(6), discrepancy)

    shared = slopes(np.mean(moments, axis=0), np.mean(differences, axis=0))
    return [q @ np.concatenate([slopes(c, d), shared])
            for q, c, d in zip(features, moments, differences, strict=True)]


def fit(history, receiving):
    """Only original predictions sum to one. Corrections enter as signed differences."""
    if receiving not in history or len(history) < 2:
        raise ValueError('Require a receiving cohort and training cohorts')
    gram = np.mean([g for k, g in history.items() if k != receiving], axis=0)
    if gram.shape != (72, 72) or not np.isfinite(gram).all():
        raise ValueError('Require 68 prediction errors and four corrections')
    constraint = np.r_[np.ones(68), np.zeros(4)]
    cost = gram + np.diag(np.where(constraint, 1.e-6, 1.e-5))

    def solve(keep):
        w = np.zeros(72)
        w[keep] = np.linalg.solve(cost[np.ix_(keep, keep)], constraint[keep])
        return w/(w @ constraint)

    return dict(personal_moments=solve(np.arange(70)),
                shared_moments=solve(np.r_[0:68, 70:72]),
                moments=solve(np.arange(72)))
