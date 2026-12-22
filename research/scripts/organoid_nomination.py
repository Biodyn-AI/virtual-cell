"""Rank candidate organoid follow-ups by estimated, patient-specific lower-tail probability."""

import hashlib

import numpy as np
from scipy.special import ndtr


def membership(scores, k):
    """Largest k scores with fractional mass at the boundary, including all-equal rows."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not 0 < k <= scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Finite patient-by-gene scores and a valid nomination budget are required")
    threshold = np.partition(scores, -k, axis=1)[:, [-k]]
    above, tied = scores > threshold, scores == threshold
    fraction = (k - above.sum(1)) / tied.sum(1)
    return (above + tied * fraction[:, None]).astype("f4")


def reference(y):
    median = np.median(y, axis=0)
    mad = 1.4826 * np.median(np.abs(y - median), axis=0)
    positive = mad[mad > 0]
    floor = np.quantile(positive, 0.10) if len(positive) else 1.0
    return median, np.maximum(mad, floor)


def gaussian_risk(location, deviation, event_budget):
    """Probability of a large depletion. Integrate each gene at a common patient-specific threshold."""
    sd = np.asarray(deviation)
    low = np.min(location - 9 * sd, axis=1, keepdims=True)
    high = np.max(location + 9 * sd, axis=1, keepdims=True)
    for _ in range(20):
        cut = (low + high) / 2
        p = ndtr((location - cut) / sd)
        more = p.sum(1, keepdims=True) > event_budget
        low = np.where(more, cut, low)
        high = np.where(more, high, cut)
    return ndtr((location - (low + high) / 2) / sd).astype("f4")


def kernel_weights(gram, cross):
    # Center the response at its source mean and map deviations by ridge regression.
    w = np.linalg.solve(gram + 0.75 * np.eye(len(gram)), cross.T).T
    return w + (1 - w.sum(1, keepdims=True)) / len(gram)


def kernel(x, q):
    mean = x.mean(0)
    sd = np.maximum(x.std(0), 0.08)
    a = np.clip((x - mean) / sd, -5, 5)
    b = np.clip((q - mean) / sd, -5, 5)
    return a @ a.T / a.shape[1], b @ a.T / a.shape[1]


def similarities(expr, query, tissue, qt, pilot=None, qp=None):
    # Bound transcriptome dimension using only source expression variability.
    axis = np.argsort(-expr.std(0), kind="stable")[:1500]
    g, c = kernel(expr[:, axis], query[:, axis])
    tg = (tissue[:, None] == tissue).astype("f4")
    tc = (qt[:, None] == tissue).astype("f4")
    gram = 0.75 * g + 0.25 * tg
    cross = 0.75 * c + 0.25 * tc
    if pilot is not None:
        pg, pc = kernel(pilot, qp)
        gram = (gram + pg) / 2
        cross = (cross + pc) / 2
    w = kernel_weights(gram, cross)
    # Cosine-like nearest patient after allowing for different training vector lengths.
    distance = np.diag(gram)[None, :] - 2 * cross
    neighbors = np.argsort(distance, axis=1, kind="stable")[:, : min(10, len(tissue))]
    local = np.zeros_like(cross)
    np.put_along_axis(local, neighbors, 1 / neighbors.shape[1], axis=1)
    tw = (tc + 4 / len(tissue)) / (tc.sum(1, keepdims=True) + 4)
    return w.astype("f4"), local, tw


def targets(y, ref, scale, standardized, budget):
    delta = (ref - y) / scale if standardized else ref - y
    return membership(delta, budget)


def folds(patient_ids):
    order = sorted(
        range(len(patient_ids)),
        key=lambda i: hashlib.sha256(
            ("organoid-nomination-development:" + str(patient_ids[i])).encode()
        ).digest(),
    )
    result = np.zeros(len(order), int)
    result[order] = np.arange(len(order)) % 5
    return result


class Nomination:
    def __init__(self, y):
        self.y = np.asarray(y, dtype="f4")
        self.ref, self.sd = reference(self.y)

    def components(self, expr, query, tissue, qt, gene_axis, weights, standardized, event_budget):
        y = self.y[:, gene_axis]
        ref = self.ref[gene_axis]
        sd = self.sd[gene_axis]
        div = sd if standardized else 1.0
        w, local, tw = weights
        counts = targets(y, ref, sd, standardized, event_budget)
        frequency = counts.mean(0)
        tissue_prob = tw @ counts
        nearest_prob = local @ counts
        indicator = np.clip(w @ counts, 0, 1)
        # Estimate patient-specific means using three source-calibrated signals. Positive is depletion.
        centered = ref - y
        ridge = w @ centered
        tissue_mean = tw @ centered
        dx = expr[:, gene_axis] - expr[:, gene_axis].mean(0)
        dy = centered - centered.mean(0)
        beta = (dx * dy).sum(0) / (1.10 * (dx**2).sum(0) + 0.005)
        own = centered.mean(0) + (query[:, gene_axis] - expr[:, gene_axis].mean(0)) * beta
        location = 0.60 * ridge + 0.20 * tissue_mean + 0.20 * own
        prob = gaussian_risk(
            location / div, sd / div if not standardized else np.ones_like(sd), event_budget
        )
        # Smoothed empirical rates still distinguish common tails; conditional ridge adds patient information.
        empirical = 0.5 * frequency + 0.25 * tissue_prob + 0.25 * nearest_prob
        base = {
            "volatility": np.broadcast_to(sd, location.shape),
            "gene_frequency": np.broadcast_to(frequency, location.shape),
            "tissue_frequency": tissue_prob,
            "neighbor_frequency": nearest_prob,
            "indicator_ridge": indicator,
            "smoothed_frequency": empirical,
            "conditional_gaussian": prob,
            "point_kernel": ridge / div,
            "point_blend": location / div,
        }
        for fname, fval in [("empirical", empirical), ("indicator", indicator)]:
            for fraction in (0.25, 0.50, 0.75):
                base[f"{fname}_{fraction:.2f}"] = fraction * prob + (1 - fraction) * fval
        return base
