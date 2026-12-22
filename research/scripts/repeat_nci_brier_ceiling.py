"""Outcome-free upper bound for simultaneously beating several Brier forecasts."""

import numpy as np
from scipy.optimize import linprog


def common_truth_ceiling(nominee, rivals, cells, alpha):
    p = np.asarray(nominee, dtype=float)
    q = np.asarray(rivals, dtype=float)
    cells = np.asarray(cells)
    if (p.ndim != 1 or not p.size or q.ndim != 2 or q.shape[0] != len(p) or q.shape[1] == 0
            or cells.shape != p.shape or not 0 < alpha < 1
            or not np.all((0 <= p) & (p <= 1)) or not np.all((0 <= q) & (q <= 1))):
        raise ValueError("Invalid binary forecast field")
    units, group, counts = np.unique(cells, return_inverse=True, return_counts=True)
    row_weight = 1 / (len(units) * counts[group])
    absent = q**2 - p[:, None]**2
    slope = -2 * (q - p[:, None])
    widths = np.stack([np.abs(slope[group == k]).mean(axis=0) for k in range(len(units))])
    radii = np.linalg.norm(widths, axis=0) * np.sqrt(np.log(1 / alpha) / 2) / len(units)
    offset = row_weight @ absent - radii
    change = row_weight[:, None] * slope
    # Relax each binary outcome to [0,1] and maximize the minimum corrected gain.
    program = linprog(np.r_[np.zeros(len(p)), -1.], A_ub=np.column_stack([-change.T, np.ones(q.shape[1])]),
                      b_ub=offset, bounds=[(0, 1)] * len(p) + [(None, None)], method="highs")
    if not program.success:
        raise RuntimeError(program.message)
    weights = np.maximum(0., -program.ineqlin.marginals)
    weights /= weights.sum()
    # Any convex combination of rival bounds upper-bounds their minimum. Maximize
    # it directly over each curve's shared outcome, independently of solver optimality.
    dual = weights @ offset + np.maximum(change @ weights, 0).sum()
    binary = (program.x[:-1] >= .5).astype(float)
    attained = np.min(offset + binary @ change)
    roundoff = np.finfo(float).eps * 32 * (len(p) + q.shape[1] + 1)
    return {
        "dual_upper": float(dual + roundoff), "binary_witness_lower": float(attained - roundoff),
        "primal_relaxation": float(-program.fun), "numerical_allowance": float(roundoff),
        "dual_rival_weights": weights.tolist(), "radii": radii.tolist(),
        "separate_rival_upper": (offset + np.maximum(change, 0).sum(axis=0)).tolist(),
    }
