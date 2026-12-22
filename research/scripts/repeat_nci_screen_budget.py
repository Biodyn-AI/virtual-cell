"""Expected screening yield at a fixed budget with exchangeable score ties."""

import numpy as np


def rank_budget(labels, scores, counts, fraction=.05):
    """Keep cluster multiplicities when allocating the budget inside each bootstrap draw."""
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != len(scores) or len(labels) != len(scores):
        raise ValueError("Scores, outcomes and row multiplicities must be aligned")
    order = np.argsort(-np.asarray(scores), kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(np.asarray(scores)[order])) + 1]
    weights = counts[:, order]
    sizes = np.add.reduceat(weights, starts, axis=1)
    positives = np.add.reduceat(weights * np.asarray(labels)[order], starts, axis=1)
    capacity = np.maximum(1, np.floor(fraction * counts.sum(1)).astype(int))
    before = np.cumsum(sizes, axis=1) - sizes
    available = np.clip(capacity[:, None] - before, 0, sizes)
    recovered = (positives * (available / np.maximum(sizes, 1))).sum(1)
    return recovered, capacity
