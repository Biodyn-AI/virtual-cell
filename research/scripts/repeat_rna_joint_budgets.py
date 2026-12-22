"""Compare calibration budgets with identical resampled chromosomes in two laboratories."""
import numpy as np


def shared_budget_gains(block_losses, weights):
    """Return one relative advantage for each resample, laboratory and budget.

    The first axis of block_losses enumerates the same chromosomes at both sites.
    The last axis starts with the nominee, followed by competing error sums within
    each chromosome. The number of genes cancels in each within-site error ratio.
    """
    losses, weights = np.asarray(block_losses, float), np.asarray(weights, float)
    if (losses.ndim != 4 or losses.shape[-1] < 2 or weights.ndim != 2
            or losses.shape[0] != weights.shape[1] or not np.isfinite(losses).all()
            or not np.isfinite(weights).all() or np.any(losses < 0) or np.any(weights < 0)):
        raise ValueError("Expected finite nonnegative block errors and matching weights")
    total = (weights @ losses.reshape(len(losses), -1)).reshape((-1, *losses.shape[1:]))
    best = total[..., 1:].min(axis=-1)
    if np.any(best <= 0):
        raise ValueError("Relative improvement requires a positive competing error")
    return 1 - total[..., 0] / best
