"""Study 593 participant kernels from paired support cells only."""
import numpy as np
from scipy.stats import rankdata


def _rank_vectors(counts):
    """Return centered, unit-length midranks and zeros for constant columns."""
    centered = rankdata(counts, axis=1, method='average') - (counts.shape[1]+1)/2.
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.where(length > 0., length, 1.)


def _similarity(profiles, noise):
    """Shrink the Gram matrix and restore each person's diagonal to one."""
    # Subtract a common origin first so identical profiles center to exact zeros.
    centered = profiles - profiles[:1]
    centered -= centered.mean(axis=0)
    vectors = centered / np.sqrt(np.sum(centered**2, axis=1, keepdims=True) + noise)
    gram = vectors @ vectors.T
    # The missing diagonal is nonnegative, so this preserves positive semidefiniteness.
    np.fill_diagonal(gram, 1.)
    return gram


def similarity(x, y):
    """Return three (6, people, people) matrices for the six focal targets.

    Both inputs must contain the same retained cells in the same order. Supply
    five visible counts in x and six paired counts in y, with no query rows.
    Each focal target's own counts are excluded from its participant profiles.
    """
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 3 or len(x) == 0 or x.shape[1] < 2 or x.shape[2] != 5
            or y.shape != (*x.shape[:2], 6)):
        raise ValueError('Require matching participants and at least two retained cells')
    for counts in (x, y):
        if (counts.dtype.kind not in 'iuf' or not np.isfinite(counts).all()
                or np.any(counts < 0) or np.any(counts != np.floor(counts))):
            raise ValueError('Require finite nonnegative integer counts')

    people, retained, _ = x.shape
    correlations = _rank_vectors(x).swapaxes(1, 2) @ _rank_vectors(y)
    log = np.log1p(y.astype(np.float64))
    means = log.mean(axis=1)
    residuals = log - means[:, None, :]
    pooled_sd = np.sqrt(np.sum(residuals**2, axis=(0, 1)) / (people*(retained-1)))
    scaled = means / np.maximum(.15, pooled_sd)

    association = np.empty((6, people, people), dtype=np.float64)
    marginal = np.empty_like(association)
    for focal in range(6):
        other = np.arange(6) != focal
        profile = correlations[:, :, other].reshape(people, 25)
        association[focal] = _similarity(profile, 25./(retained-1))
        marginal[focal] = _similarity(scaled[:, other], 5./retained)
    rotated = np.roll(association, 1, axis=(1, 2))
    return {'association': association, 'rotated': rotated, 'marginal': marginal}
