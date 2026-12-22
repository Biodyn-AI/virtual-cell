"""Use cross-fitted reference rank uncertainty in the six-marker kernel model."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import rankdata

from scripts.repeat_percentile_strength import FACTORS, predict as strength, score


def variance(cdf):
    """Variance of a reference draw's midrank against the pooled peer CDF."""
    cdf = np.asarray(cdf, dtype=float)
    if (cdf.shape != (128, 6, 64) or not (cdf.min() >= 0 and cdf.max() <= 1)
            or np.diff(cdf).min() < -1.e-5):
        raise ValueError('Require 128 cross-fitted six-marker CDFs with 64 cutpoints')
    # Match count_ranks, including the mass above the final cutpoint.
    mass = np.diff(np.maximum.accumulate(cdf, axis=-1), axis=-1, prepend=0., append=1.)
    peer = mass.mean(0)
    mid = peer.cumsum(-1) - .5*peer
    mean = (mass*mid).sum(-1, keepdims=True)
    return (mass*(mid-mean)**2).sum(-1)


def _adjust(covariance, response, cross):
    """Fit an unpenalized intercept using generalized least squares."""
    rhs = np.column_stack([response, np.ones_like(response)])
    fitted, precision = solve(covariance, rhs, assume_a='pos').T
    intercept = fitted.sum()/precision.sum()
    return cross @ (fitted-intercept*precision) + intercept


def predict(x, y, query, direct, count, variance):
    """Compare constant, rotated and cell-matched noise on identical inputs."""
    variance = np.asarray(variance, dtype=float)
    if variance.shape != (128, 6) or not np.isfinite(variance).all() or variance.min() < 0:
        raise ValueError('Require finite nonnegative variance for each reference marker')
    # Reuse the original predictor for validation and an exact baseline.
    constant = strength(x, y, query, direct, count)[0]['strength']
    start = .75*count + .25*direct
    residual = (rankdata(y, axis=0)-.5)/128 - start[:128]
    log = np.log1p(np.vstack((x, query)).astype(float))
    z = (log-log[:128].mean(0))/log[:128].std(0).clip(.15)
    visible = np.exp(-cdist(z, z[:128], 'sqeuclidean')/12)
    similar = np.exp(-cdist(count, count[:128], 'sqeuclidean')/.24)

    def weighted(noise):
        scores = np.empty((6, len(FACTORS)))
        predictions = np.empty((len(query), 6, len(FACTORS)))
        for j in range(6):
            traits = np.column_stack([count[:, j]-.5, direct[:, j]-count[:, j]])
            linear = .04*traits @ traits[:128].T
            diagonal = np.diag(noise[:, j])
            for i, k in enumerate(FACTORS):
                kernel = linear + .0004*(k*visible+similar)
                covariance = kernel[:128] + diagonal
                scores[j, i] = score(residual[:, j], covariance)
                correction = _adjust(covariance, residual[:, j], kernel[128:])
                pred = start[128:, j] + correction
                predictions[:, j, i] = (pred-pred.mean()+.5).clip(0, 1)
        weights = softmax(.5*(scores+scores.mean(0)), axis=-1)
        return (predictions*weights).sum(-1).clip(0, 1)

    # Deterministic markers have no relative uncertainty signal.
    mean = variance.mean(0)
    relative = np.divide(variance, mean, out=np.ones_like(variance), where=mean > 0)
    noise = .06*relative.clip(.25, 4.)
    return dict(noise_constant=constant, noise_rotated=weighted(np.roll(noise, 1, axis=0)),
                noise_local=weighted(noise))
