"""Transfer measured Chicago control RNA decay to a six-hour label-retention assay."""
from collections import defaultdict
from hashlib import sha256

import numpy as np


def chicago_features(initial, measured, training):
    """Keep both preparations and extrapolate their available log2 changes to six hours."""
    initial = np.asarray(initial, dtype=float)
    measured, training = np.asarray(measured, float), np.asarray(training, float)
    if (initial.ndim != 1 or measured.shape != (len(initial), 2)
            or training.ndim != 2 or training.shape[1] != 2
            or not np.isfinite(training).any(axis=0).all()
            or not np.isfinite(initial).all() or np.any((initial < 0) | (initial > 1))):
        raise ValueError("Expected initial fractions and two measured Chicago preparations")
    bounds = np.nanquantile(np.where(np.isfinite(training), training, np.nan),
                            [.01, .5, .99], axis=0)
    observed = np.isfinite(measured)
    clipped = np.clip(np.where(observed, measured, bounds[1]), bounds[0], bounds[2])
    count = observed.sum(axis=1)
    # One preparation supplies the whole rate when the second one is absent.
    # A missing gene receives the population median for each preparation.
    rate = np.divide((clipped * observed).sum(axis=1), count,
                     out=np.full(len(initial), bounds[1].mean()), where=count > 0)
    projection = initial * np.exp2(3 * np.minimum(0., rate))
    return np.column_stack((clipped, observed, projection))


def permuted_donors(genes, initial):
    """Reassign paired measurements within ten baseline strata, keeping regions together."""
    groups = defaultdict(list)
    for gene, value in zip(genes, initial, strict=True):
        groups[gene].append(value)
    if len(groups) < 2:
        raise ValueError("At least two independent genes are required")
    ordered = sorted(groups, key=lambda g: (np.median(groups[g]), g))
    assignment = {}
    for stratum in np.array_split(ordered, min(10, len(ordered) // 2)):
        # A hash fixes the cycle independently of measurements and downstream labels.
        cycle = sorted(stratum, key=lambda g: sha256(("chicago-retention/" + g).encode()).digest())
        assignment.update(zip(cycle, cycle[1:] + cycle[:1]))
    return np.asarray([assignment[g] for g in genes])
