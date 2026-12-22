"""Estimate how much of an observed four-hour RNA change transfers to a later culture."""
import numpy as np


def culture_variance(log_abundance, calibration):
    """Estimate between-culture dispersion after removing each library's common shift."""
    libraries = np.asarray(log_abundance, dtype=float)
    calibration = np.asarray(calibration)
    if (libraries.ndim != 2 or libraries.shape[1] < 2 or calibration.dtype != bool
            or calibration.shape != (len(libraries),) or not calibration.any() or not np.isfinite(libraries).all()):
        raise ValueError('Expected at least two measured cultures and a nonempty calibration mask')
    centered = libraries - libraries.mean(axis=1, keepdims=True)
    offsets = np.median(centered[calibration], axis=0)
    return np.var(libraries - offsets, axis=1, ddof=1)


def transport_slope(latent_slope, observed_variance, early_noise, shared_noise):
    """Attenuate a latent slope and restore covariance from a reused baseline culture.

    All variances use squared log2 units. Shared noise is zero for distinct baseline
    cultures. A group with no early variation provides no identifiable slope.
    """
    terms = np.asarray([latent_slope, observed_variance, early_noise, shared_noise], dtype=float)
    if not np.isfinite(terms).all() or np.any(terms < 0) or shared_noise > early_noise + 1e-12:
        raise ValueError('Expected finite nonnegative variances and a valid shared component')
    if observed_variance <= 1e-12:
        return 0.
    signal = max(0., observed_variance - early_noise)
    return float(np.clip((latent_slope * signal + shared_noise) / observed_variance, 0., 2.))
