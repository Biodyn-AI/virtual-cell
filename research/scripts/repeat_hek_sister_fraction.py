"""Use a measured sister culture to update an earlier forecast of RNA conversion."""
import numpy as np


def count_posterior(prior, reference, concentration, cap):
    """Pool an expected fraction with eligible bases from one measured culture."""
    prior = np.asarray(prior, dtype=float)
    reference = np.asarray(reference)
    if reference.shape != (len(prior), 2) or not np.isfinite(reference).all():
        raise ValueError("Reference must contain covered and converted base counts per gene")
    depth, events = reference.T
    if (depth < 0).any() or (events < 0).any() or (events > depth).any():
        raise ValueError("Invalid reference base counts")
    if (not np.isfinite(prior).all() or ((prior < 0) | (prior > 1)).any()
            or not np.isfinite(concentration) or concentration <= 0):
        raise ValueError("Expected physical prior fractions and a positive concentration")
    if cap is not None and (not np.isfinite(cap) or cap <= 0):
        raise ValueError("The reference depth cap must be positive")
    effective = depth if cap is None else np.minimum(depth, cap)
    fraction = np.divide(events, depth, out=np.zeros_like(prior), where=depth > 0)
    return (concentration*prior + effective*fraction)/(concentration+effective)


def choose_posterior(prior, reference, targets, uncapped=False):
    """Select the smallest concentration and first cap among equal historical errors."""
    if not len(targets) or not np.isfinite(targets).all() or np.shape(targets) != np.shape(prior):
        raise ValueError("Historical target fractions must align with the prior")
    caps = (None,) if uncapped else (16., 64., 256., 1024., None)
    best_loss, selected = np.inf, None
    for concentration in (1., 4., 16., 64., 256., 1024., 4096., 16384.):
        for cap in caps:
            values = count_posterior(prior, reference, concentration, cap)
            loss = np.abs(values-targets).mean()
            if loss < best_loss:
                best_loss, selected = loss, (concentration, cap)
    return selected


def reference_features(early, prior, scale, reference):
    """Build the public and conventional input from the designated sister alone."""
    depth, events = reference.T
    fraction = np.divide(events, depth, out=np.asarray(prior, dtype=float).copy(), where=depth > 0)
    if (scale <= 0).any():
        raise ValueError("A nonzero earlier site scale is required")
    return np.column_stack([early, prior/scale, fraction, fraction/scale,
                            np.log1p(depth), np.log1p(events), (fraction-prior)/scale])
