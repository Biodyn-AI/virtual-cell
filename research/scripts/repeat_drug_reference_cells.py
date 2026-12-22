"""Estimate a target cell's dose-curve residual from matched reference cells."""

import numpy as np


def scaffold_weights(scaffolds, compounds):
    """Split mass equally between scaffolds, their compounds and observed cells."""
    scaffolds = np.asarray(scaffolds)
    compounds = np.asarray(compounds)
    if scaffolds.ndim != 1 or scaffolds.shape != compounds.shape or not len(scaffolds):
        raise ValueError("Expected matched scaffold and compound identifiers")
    weights = np.empty(len(scaffolds))
    groups = np.unique(scaffolds)
    for group in groups:
        rows = scaffolds == group
        _, index, counts = np.unique(compounds[rows], return_inverse=True, return_counts=True)
        weights[rows] = 1 / (len(groups) * len(counts) * counts[index])
    return weights


def crossed_scaffold_weights(scaffold, compound, cell, date, scaffold_counts, cell_counts, date_counts):
    """Return one normalized weight per observation in each crossed bootstrap draw.

    The integer identifiers must be consecutive and each compound must belong
    to one scaffold. A draw with no represented observation has zero weight.
    """
    scaffold, compound, cell, date = [np.asarray(c, dtype=int) for c in (scaffold, compound, cell, date)]
    sw, cw, dw = [np.asarray(w, dtype=float) for w in (scaffold_counts, cell_counts, date_counts)]
    if (any(c.shape != scaffold.shape for c in (compound, cell, date))
            or any(w.ndim != 2 or len(w) != len(sw) or (w < 0).any() for w in (sw, cw, dw))):
        raise ValueError("Invalid group indices or bootstrap counts")
    weights = cw[:, cell] * dw[:, date]
    represented = np.zeros_like(sw)
    for group in np.unique(compound):
        rows = np.flatnonzero(compound == group)
        sid = scaffold[rows[0]]
        if np.any(scaffold[rows] != sid):
            raise ValueError("A compound belongs to multiple scaffolds")
        total = weights[:, rows].sum(axis=1)
        weights[:, rows] /= np.maximum(total, 1)[:, None]
        represented[:, sid] += total > 0
    scaffold_mass = sw / np.maximum(represented, 1)
    weights *= scaffold_mass[:, scaffold]
    return weights / np.maximum((sw * (represented > 0)).sum(axis=1), 1)[:, None]


def monotone_middle(doses, neighbors):
    """Fit a decreasing isotonic curve to the four observed neighboring doses."""
    from sklearn.isotonic import isotonic_regression

    grid, values = np.asarray(doses), np.asarray(neighbors)
    if (grid.shape != (len(values), 5) or values.shape != (len(grid), 4)
            or not np.isfinite(grid).all() or not np.isfinite(values).all() or (np.diff(grid) <= 0).any()):
        raise ValueError("Expected four observations on a strictly increasing five-dose grid")
    fraction = (grid[:, 2] - grid[:, 1]) / (grid[:, 3] - grid[:, 1])
    curves = np.stack([isotonic_regression(row.astype(float), increasing=False) for row in values])
    return curves[:, 1] + fraction * (curves[:, 2] - curves[:, 1])


def residual_intervals(center, observed, scale, scaffolds, compounds):
    """Calibrate receiving intervals on all earlier scaffolds and cross-fit calibration intervals."""
    center, observed, scale = map(lambda value: np.asarray(value, dtype=float), (center, observed, scale))
    scaffolds, compounds = np.asarray(scaffolds), np.asarray(compounds)
    if (center.ndim != 1 or any(v.shape != center.shape for v in (observed, scale, scaffolds, compounds))
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any()
            or np.isinf(observed).any()):
        raise ValueError("Expected finite centers and positive scales with NaN reserved for held outcomes")
    calibration = np.isfinite(observed)
    groups = np.unique(scaffolds[calibration])
    if len(groups) < 2 or np.isin(scaffolds[~calibration], groups).any():
        raise ValueError("Need disjoint calibration and receiving scaffolds")
    levels = [.05, .25, .5, .75, .95]
    errors = (observed - center) / scale
    intervals = np.empty((len(center), 5))
    for group in [None, *groups]:
        learn = calibration if group is None else calibration & (scaffolds != group)
        query = ~calibration if group is None else scaffolds == group
        order = np.argsort(errors[learn], kind="stable")
        weights = scaffold_weights(scaffolds[learn], compounds[learn])[order]
        quantiles = np.interp(levels, (np.cumsum(weights) - weights / 2) / weights.sum(), errors[learn][order])
        intervals[query] = center[query, None] + scale[query, None] * quantiles
    return intervals


def reference_corrections(neighbors, references, residuals):
    """Return the mean, shape-weighted mean and median reference residual."""
    target = np.asarray(neighbors, dtype=float)
    reference = np.asarray(references, dtype=float)
    residual = np.asarray(residuals, dtype=float)
    if (target.ndim != 2 or target.shape[1] != 4 or reference.shape != (len(target), 8, 4)
            or residual.shape != reference.shape[:2]):
        raise ValueError("Expected four neighbors and eight registered reference cells per curve")
    if not all(np.isfinite(v).all() for v in (target, reference, residual)):
        raise ValueError("Missing physical reference or target neighbor")
    distance = np.mean((target[:, None, :] - reference) ** 2, axis=2)
    # The median makes this bandwidth specific to the variation between this
    # drug's reference cells. The floor is one percent of control viability.
    bandwidth = np.maximum(np.median(distance, axis=1), .01 ** 2)
    weight = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / bandwidth[:, None])
    weighted = (weight * residual).sum(axis=1) / weight.sum(axis=1)
    return np.column_stack((residual.mean(axis=1), weighted, np.median(residual, axis=1)))
