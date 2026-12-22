"""Estimate a concentration-specific prior across historical cell lines on native growth and log-growth ratios."""

import math
import numpy as np


def growth(treated_log, vehicle_log):
    if (
        vehicle_log <= 0
        or not math.isfinite(vehicle_log)
        or not math.isfinite(treated_log)
    ):
        raise ValueError(
            "A finite growing vehicle and finite modeled treatment are required"
        )
    return (
        100
        * math.expm1(treated_log)
        / (math.expm1(vehicle_log) if treated_log > 0 else 1.0)
    )


def summarize_cell(history):
    """One vote per physical cell line; adjacent differences are between dates, after pooling lots within each date."""
    history = np.asarray(history, float)
    if (
        history.ndim != 2
        or history.shape[1] != 2
        or not len(history)
        or not np.isfinite(history).all()
    ):
        raise ValueError("Invalid dated peer history")
    return np.median(history, axis=0), (
        np.median(np.abs(np.diff(history, axis=0)), axis=0) / 0.9539
        if len(history) > 1
        else None
    )


def peer_shrink(own, summaries, subject):
    own = np.asarray(own, float)
    other = [record for cell, record in summaries.items() if cell != subject]
    repeat = [diff for _, diff in other if diff is not None]
    n, r = len(other), len(repeat)
    center = np.median([v for v, _ in other], axis=0) if n else own.copy()
    tau = (
        1.4826 * np.median(np.abs(np.asarray([v for v, _ in other]) - center), axis=0)
        if n
        else np.zeros(2)
    )
    sigma = np.median(repeat, axis=0) if r else np.zeros(2)
    if n < 3:
        weight = np.ones(2)
    elif r < 3:
        weight = np.full(2, 0.5)
    else:
        variance = tau**2 + sigma**2
        weight = np.clip(
            np.divide(tau**2, variance, out=np.full(2, 0.5), where=variance != 0),
            0.1,
            0.9,
        )
    return weight * own + (1 - weight) * center, center, tau, sigma, n, r, weight


def monotone_three(values):
    """Least-squares projection onto descending dose responses, pooling only adjacent order violations."""
    if len(values) != 3:
        raise ValueError("A three-dose assay is required")
    blocks = []
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            right, n2 = blocks.pop()
            left, n1 = blocks.pop()
            blocks.append([(left * n1 + right * n2) / (n1 + n2), n1 + n2])
    return np.array([v for v, count in blocks for _ in range(count)])
