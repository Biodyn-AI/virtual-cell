"""Estimate a transcript's relative decay rate from independent human studies and exon properties."""

import numpy as np


def transcript_priors(centered_rates, annotation, *, neighbors=64):
    """Return observed and imputed log-rate offsets, and the number of contributing studies.

    Each row describes one transcript or gene. Each rate column is one study's
    replicate median after centering each original sample in log inverse hours.
    Missing sequence information or an empty donor panel yields a zero offset
    for an unmeasured gene, corresponding to the typical assay-specific rate.
    """
    rates = np.asarray(centered_rates, dtype=float)
    features = np.asarray(annotation, dtype=float)
    if (rates.ndim != 2 or features.ndim != 2 or len(rates) != len(features)
            or not rates.shape[1] or not features.shape[1]
            or not isinstance(neighbors, (int, np.integer)) or neighbors < 1
            or np.isinf(rates).any() or np.isinf(features).any()):
        raise ValueError("Expected aligned study rates and sequence features, with NaN for missing observations")

    support = np.isfinite(rates).sum(axis=1)
    measured = np.zeros(len(rates))
    measured[support > 0] = np.nanmedian(rates[support > 0], axis=1)
    filled = measured.copy()
    annotated = np.isfinite(features).all(axis=1)
    donors = annotated & (support > 0)
    if not donors.any():
        return measured, filled, support

    # Scale with measured historical donors only. A sequence feature that is
    # constant among donors contributes no information about their order.
    center = np.median(features[donors], axis=0)
    lo, hi = np.quantile(features[donors], [.25, .75], axis=0)
    scale = np.where(hi > lo, hi - lo, np.inf)
    historical = (features[donors] - center) / scale
    velocities = measured[donors]
    k = min(neighbors, len(velocities))
    for row in np.flatnonzero(annotated & (support == 0)):
        query = (features[row] - center) / scale
        distances = np.linalg.norm(historical - query, axis=1)
        radius = np.partition(distances, k - 1)[k - 1]
        # Include every donor tied at the outer boundary, including duplicates.
        included = distances <= radius + 1e-12 * max(1.0, radius)
        filled[row] = np.median(velocities[included])
    return measured, filled, support
