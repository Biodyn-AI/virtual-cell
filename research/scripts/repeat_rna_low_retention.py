"""Rank held genes by their later conversion-positive RNA fraction."""

import numpy as np


def chromosome_concordance(predictions, low, chromosomes, draws):
    """ROC AUC and exact per-draw AUC when sampling entire chromosomes with replacement."""
    predictions, low, chromosomes = map(np.asarray, (predictions, low, chromosomes))
    if (predictions.ndim != 2 or low.shape != (len(predictions),) or chromosomes.shape != low.shape
            or low.dtype != np.bool_ or not np.isfinite(predictions).all() or low.all() or not low.any()):
        raise ValueError('Expected finite forecasts and both classes on aligned genes')
    groups, indices = np.unique(chromosomes, return_inverse=True)
    draws = np.asarray(draws)
    if draws.ndim != 2 or draws.shape[1] != len(groups) or np.any(draws < 0):
        raise ValueError('Draws must have one nonnegative multiplicity per chromosome')

    # Every case-control pair appears once for each copy of each participating gene.
    # This includes pairs within the same chromosome when it is sampled multiple times.
    case_chrom = indices[low]
    other_chrom = indices[~low]
    n = len(groups)
    case_counts = np.bincount(case_chrom, minlength=n)
    other_counts = np.bincount(other_chrom, minlength=n)
    denominators = (case_counts[:, None] * other_counts).ravel()
    concordant = np.empty((n, n, predictions.shape[1]))
    for col, values in enumerate(predictions.T):
        cases = values[low]
        for group in range(n):
            # Searching sorted controls avoids materializing every pair of genes.
            controls = np.sort(values[(~low) & (indices == group)])
            left = np.searchsorted(controls, cases, side='left')
            right = np.searchsorted(controls, cases, side='right')
            credits = len(controls) - right + .5 * (right - left)
            concordant[:, group, col] = np.bincount(case_chrom, weights=credits, minlength=n)
    concordant = concordant.reshape(n * n, predictions.shape[1])

    weights = (draws[:, :, None] * draws[:, None, :]).reshape(len(draws), -1)
    pairs = weights @ denominators
    valid = pairs > 0
    return concordant.sum(axis=0) / denominators.sum(), (weights[valid] @ concordant) / pairs[valid, None]
