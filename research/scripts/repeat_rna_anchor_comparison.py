"""Compare direct and physically anchored forecasts on the same RNA read counts."""

import numpy as np


def paired_gain(chromosomes, observed_counts, candidate, reference):
    """Positive gain means lower candidate MAE. Resample whole chromosomes."""
    chromosomes, counts, candidate, reference = map(
        np.asarray, (chromosomes, observed_counts, candidate, reference))
    if (chromosomes.ndim != 1 or counts.shape != (len(chromosomes), 2)
            or candidate.shape != chromosomes.shape or reference.shape != chromosomes.shape
            or not np.isfinite(candidate).all() or not np.isfinite(reference).all()
            or (counts < 0).any() or (counts[:, 0] > counts[:, 1]).any()):
        raise ValueError("Expected aligned gene predictions and valid positive and total counts")
    measured = counts[:, 1] > 0
    if not measured.any():
        raise ValueError("No measurable genes")
    truth = counts[measured, 0] / counts[measured, 1]
    loss = np.abs(candidate[measured] - truth)
    baseline = np.abs(reference[measured] - truth)
    chrom, groups = np.unique(chromosomes[measured], return_inverse=True)
    totals = np.bincount(groups, weights=baseline - loss)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(20261214)
    samples = rng.multinomial(len(chrom), np.full(len(chrom), 1 / len(chrom)), 8192)
    gains = (samples @ totals) / (samples @ sizes)
    return dict(genes=len(truth), chromosomes=len(chrom), candidate_mae=float(loss.mean()),
                reference_mae=float(baseline.mean()), gain=float((baseline - loss).mean()),
                interval=np.quantile(gains, [.025, .975]).tolist())
