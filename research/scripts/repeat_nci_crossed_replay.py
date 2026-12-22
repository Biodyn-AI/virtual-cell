"""Replay crossed cell, chemical and acquisition-date sampling on observed curve losses."""

import numpy as np


def resample_curve_losses(losses, cells, drugs, dates, *, draws=16384, seed):
    """Return one equal-cell-weighted loss per model for every nonempty bootstrap draw."""
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or not len(losses) or not np.isfinite(losses).all() or draws < 1:
        raise ValueError("Expected finite curve losses and positive bootstrap size")
    units = [np.asarray(key) for key in (cells, drugs, dates)]
    if any(key.shape != (len(losses),) for key in units):
        raise ValueError("Each curve needs one cell, compound and date")
    rng = np.random.default_rng(seed)
    counts = []
    indices = []
    for key in units:
        levels, group = np.unique(key, return_inverse=True)
        n = len(levels)
        counts.append(rng.multinomial(n, np.full(n, 1/n), draws))
        indices.append(group)

    cell, drug, date = indices
    order = np.argsort(cell, kind="stable")
    cell, drug, date, losses = cell[order], drug[order], date[order], losses[order]
    starts = np.r_[0, 1 + np.flatnonzero(cell[1:] != cell[:-1])]
    cell_count, drug_count, date_count = counts
    output = []
    # Normalize curve weights inside each sampled cell before pooling cells.
    # A sampled line with no surviving drug-date crossing contributes no mass.
    for first in range(0, draws, 64):
        batch = slice(first, first+64)
        mass = drug_count[batch][:, drug] * date_count[batch][:, date]
        in_cell = np.add.reduceat(mass, starts, axis=1)
        weights = mass / np.maximum(1, in_cell[:, cell]) * cell_count[batch][:, cell]
        total = weights.sum(axis=1)
        valid = total > 0
        if valid.any():
            output.append((weights[valid] @ losses) / total[valid, None])
    return np.concatenate(output) if output else np.empty((0, losses.shape[1]))
