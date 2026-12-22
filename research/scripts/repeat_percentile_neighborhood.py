"""Within-person conditional ranks using only the six measured channels."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from scripts.repeat_percentile_cohort import _center, _kernel
from scripts.repeat_percentile_dpt import NAMES as ORIGINAL
from scripts.repeat_percentile_regret import optimize
from scripts.repeat_percentile_score import percentile


NAMES = ORIGINAL + ['neighbor_marginal', 'neighbor_shuffled', 'neighbor_conditional']


def neighbors(counts, n=32):
    """Rank each channel against n neighbors selected without that channel."""
    if (counts.ndim != 2 or counts.shape[1] != 6 or counts.dtype.kind not in 'ui'
            or not isinstance(n, int) or not 1 <= n < len(counts) or counts.min() < 0):
        raise ValueError('Require six nonnegative integer inputs and enough other cells')
    # Doubled midranks give exact squared-distance ties even for discrete counts.
    ranks = 2.*rankdata(counts, axis=0)
    distance = cdist(ranks, ranks, 'sqeuclidean')
    np.fill_diagonal(distance, np.inf)
    out = np.empty((len(counts), 12))
    for j in range(6):
        channel = counts[:, j]
        d = distance - np.square(ranks[:, j, None]-ranks[:, j])
        boundary = np.partition(d, n-1, axis=1)[:, n-1:n]
        inside, tied = d < boundary, d == boundary
        w = (inside + tied*((n-inside.sum(1))/tied.sum(1))[:, None])/n
        # The difference of the two tail weights is twice the centered midrank.
        lower = (w*(channel < channel[:, None])).sum(1)
        upper = (w*(channel > channel[:, None])).sum(1)
        out[:, j] = .5*np.sqrt(12)*(lower-upper)
        log = np.log1p(channel.astype(float))
        out[:, 6+j] = np.sqrt((w*np.square(log-w @ log[:, None])).sum(1))
    return out


def estimate(visible, counts, prior, labels, extra):
    """Extend the fixed residual kernel, keeping the prior and penalty unchanged."""
    if extra is not None and (len(visible) != len(extra) or any(
            t.shape != (len(x), 12) or not np.isfinite(t).all() for x, t in zip(visible, extra))):
        raise ValueError('Require twelve neighborhood summaries for every visible cell')
    ref, profiles, initial = [np.vstack([v[:128] for v in group])
                              for group in (visible, counts, prior)]
    residual = np.vstack([percentile(y) for y in labels])-initial
    added = None if extra is None else np.vstack([v[:128] for v in extra])

    def gram(x, p, local):
        values = _kernel(x, p, ref, profiles)
        if added is not None:
            values += .25*np.exp(-cdist(local, added, 'sqeuclidean')/12.)
        return values

    kernel = gram(ref, profiles, added)
    for i in range(len(visible)):
        block = slice(i*128, (i+1)*128)
        kernel[block, block] *= 1.25
    centered = _center(_center(kernel, 128).T, 128)
    centered.flat[::len(centered)+1] += 1./.064
    weights = solve(centered, _center(residual, 128), assume_a='pos', overwrite_a=True)
    predictions = []
    for i, (x, p, base) in enumerate(zip(visible, counts, prior, strict=True)):
        local = None if extra is None else extra[i][128:]
        cross = gram(x[128:], p[128:], local)
        cross[:, i*128:(i+1)*128] *= 1.25
        prediction = base[128:]+cross @ weights
        predictions.append((prediction-prediction.mean(0)+.5).clip(0, 1))
    return predictions


def fit(history, receiving, labels):
    """Each matched model adds just one kernel forecast to the original 70."""
    if receiving not in history or list(labels) != NAMES:
        raise ValueError('Require receiving cohort and ordered isolated forecasts')
    source = np.stack([v for k, v in history.items() if k != receiving])
    prior = np.full(len(labels), 1./len(labels))
    return {name+'_fit': optimize(source, prior, keep=np.r_[:70, j], uniform=True)[0]
            for j, name in enumerate(NAMES[70:], start=70)}
