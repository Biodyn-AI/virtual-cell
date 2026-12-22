"""Combine chromosome-held-out RNA forecasts and compare to an additive assay correction."""

import numpy as np


def select_weights(predictions, observed, chromosomes, allowed=(0, 1, 2)):
    """Select a near-uniform simplex blend within one paired cluster standard error."""
    if predictions.shape != (len(observed), 3) or len(chromosomes) != len(observed):
        raise ValueError("Expected three aligned forecasts for each calibration gene")
    units, group, counts = np.unique(chromosomes, return_inverse=True, return_counts=True)
    if len(units) < 2 or not (np.isfinite(predictions).all() and np.isfinite(observed).all()):
        raise ValueError("Calibration requires finite observations from multiple chromosomes")
    grid = np.array([(a, b, 20-a-b) for a in range(21) for b in range(21-a)]) / 20
    excluded = [i for i in range(3) if i not in allowed]
    grid = grid[(grid[:, excluded] == 0).all(axis=1)]
    if not len(grid):
        raise ValueError("At least one component must be available")
    # Centering the component columns makes duplicate predictions tie exactly.
    estimates = predictions[:, [0]] + (predictions - predictions[:, [0]]) @ grid.T
    errors = abs(estimates - observed[:, None])
    means = errors.mean(axis=0)
    winner = np.argmin(means)
    excess = errors - errors[:, [winner]]
    group_sum = np.zeros((len(units), len(grid)))
    np.add.at(group_sum, group, excess)
    centered = group_sum - counts[:, None] * excess.mean(axis=0)
    standard_error = np.sqrt((len(units)/(len(units)-1)) * (centered**2).sum(axis=0)) / len(observed)
    near = np.flatnonzero(means - means[winner] <= standard_error + 1e-14)
    uniform = np.zeros(3)
    uniform[list(allowed)] = 1/len(allowed)
    distance = np.round(((grid-uniform)**2).sum(axis=1), 14)
    selected = min(near, key=lambda i: (distance[i], means[i], tuple(grid[i])))
    return grid[selected], grid[winner]


def fit_offset(source, observed, query, hours):
    """Match the recovery-calibration interface with a source-specific log-rate shift."""
    difference = observed - source
    shift = np.median(difference)
    idx = np.arange(len(source))
    held = np.array([np.median(difference[idx != i]) for i in idx])
    return query + shift, source + held, float(shift)
