"""Paired donor inference for locked surface protein forecasts on a discrete log-count grid."""
import numpy as np
from scipy.special import logsumexp

from scripts.repeat_surface_network import GRID

WIDTHS = np.diff(np.log1p(GRID))
ALPHA = .05 / (201 * 202)


def pair_indices(size, omit=None):
    columns = np.arange(size)
    if omit is not None:
        columns = np.delete(columns, omit)
    i, j = np.triu_indices(len(columns), 1)
    return columns[i], columns[j]


def loss_table(cdf, y, omit=None):
    """Scores of every individual and each eligible equal-weight pair, without storing blends."""
    error = np.subtract(cdf, y[..., None] <= GRID[:-1], dtype='float64')
    error *= np.sqrt(WIDTHS)
    matrix = error.reshape(len(cdf), -1)
    gram = matrix @ matrix.T / y.size
    individual = np.diag(gram)
    i, j = pair_indices(len(cdf), omit)
    return np.r_[individual, (individual[i] + individual[j] + 2 * gram[i, j]) / 4]


def bootstrap_lower(gains, alpha=ALPHA):
    """Conservative lower quantile of the *empirical* donor bootstrap.

    For each rival apply the Chernoff inequality for the mean of n donor draws
    with replacement. Union-bound over rivals. Taking the best bound per column
    is deterministic, and the sample minimum is also a valid support bound.
    This is no guarantee of coverage for the underlying donor population.
    """
    n, m = gains.shape
    scale = np.maximum(1e-12, gains.std(0))
    centered = (gains - gains.mean(0)) / scale
    bound = gains.min(0)
    for t in np.geomspace(.05, 100, 96):
        log_moment = logsumexp(-t * centered, axis=0) - np.log(n)
        value = (np.log(alpha / m) / n - log_moment) / t
        bound = np.maximum(bound, gains.mean(0) + value * scale)
    return float(bound.min())


def intervals(values, *, two_sites=False):
    lo, lower, upper, hi = np.quantile(values, [.003125, .025, .975, .996875], axis=0)
    limits = {'interval95': np.stack((lower, upper), axis=-1).tolist(),
              'interval99_375': np.stack((lo, hi), axis=-1).tolist()}
    if two_sites:
        limits['interval97_5'] = np.quantile(values, [.0125, .9875], axis=0).T.tolist()
    return limits


def envelope(scores, names, nominee, draws=65536, seed=201, detailed=False, *,
             alpha=ALPHA, two_sites=False):
    """Reselect the most accurate eligible rival within each paired donor draw."""
    n, m = scores.shape
    indices = np.delete(np.arange(m), nominee)
    mean = scores.mean(0)
    best = indices[mean[indices].argmin()]
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    candidate = counts @ scores[:, nominee] / n
    sampled = np.full(draws, np.inf)
    fixed = {}
    for start in range(0, len(indices), 32):
        cols = indices[start:start+32]
        rivals = counts @ scores[:, cols] / n
        sampled = np.minimum(sampled, rivals.min(1))
        if detailed:
            ci = intervals(rivals - candidate[:, None], two_sites=two_sites)
            for j, k in enumerate(cols):
                fixed[names[k]] = dict(loss=float(mean[k]), gain=float(mean[k] - mean[nominee]),
                                       **{key: v[j] for key, v in ci.items()})
    paired = scores[:, indices] - scores[:, nominee, None]
    omitted = (paired.sum(0) - paired) / (n - 1)
    gain = mean[best] - mean[nominee]
    stats = dict(donors=n, draws=draws, seed=seed, competitors=len(indices), winner=names[best],
                 rank=int(1 + (mean < mean[nominee]).sum()), loss=float(mean[nominee]),
                 rival_loss=float(mean[best]), gain=float(gain), percent=float(100 * gain / mean[best]),
                 **intervals(sampled - candidate, two_sites=two_sites),
                 percent_uncertainty=intervals(100 * (sampled - candidate) / sampled, two_sites=two_sites)
                 if np.all(sampled > 0) else None,
                 serial_alpha=alpha, serial_bootstrap_lower=bootstrap_lower(paired, alpha),
                 leave_one_gain=omitted.min(1).tolist(),
                 donor_gains_vs_point_rival=(scores[:, best] - scores[:, nominee]).tolist())
    if detailed:
        stats['every_fixed_rival'] = fixed
    return stats


def permuted_scores(cdf, y, rng, draws=1000):
    """Assign the same predicted seven-marker vector to a random actual cell of the donor."""
    truth = (y[..., None] <= GRID[:-1]).astype(float)
    expected = ((cdf.astype(float)**2) @ WIDTHS).mean()
    actual = (truth @ WIDTHS).mean()
    cross = (cdf * WIDTHS).reshape(len(y), -1) @ truth.reshape(len(y), -1).T
    assignments = rng.permuted(np.broadcast_to(np.arange(len(y)), (draws, len(y))), axis=1)
    return expected + actual - 2 * cross[np.arange(len(y)), assignments].mean(1) / y.shape[1]


def median_error(cdf, y):
    medians = GRID[np.count_nonzero(cdf < .5, axis=-1)]
    return np.abs(np.log1p(medians) - np.log1p(y.astype(float))).mean(axis=(1, 2))
