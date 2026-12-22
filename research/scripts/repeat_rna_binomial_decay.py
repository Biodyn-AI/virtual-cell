"""Predict a four-hour labeled fraction from two binomial measurements and historical decay."""

import numpy as np
from scipy.special import logsumexp

NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)
# A fixed rate grid makes the prior density constant per unit log rate.
RATES = np.geomspace(np.log(2) / 256, np.log(2) / 0.125, 257)
RETENTION = np.exp(-2 * RATES)
NOMINEE = "early/width0.75/power0.5/median"


def conditional_grid(l0, n0, l2, n2, retention):
    """Integrate over the latent washout fraction conditional on each rate.

    Center quadrature on the interior mode of the two-binomial likelihood times
    its Beta(1.5, 1.5) level prior. A fixed grid over [0,1] would miss the peak
    for well-measured genes. Common binomial and prior constants cancel.
    """
    a, b, c = l0 + l2 + 0.5, n0 - l0 + 0.5, n2 - l2
    linear = a * (1 + retention) + b + c * retention
    discriminant = np.maximum(0, linear**2 - 4 * a * retention * (a + b + c))
    mode = np.clip(2 * a / (linear + np.sqrt(discriminant)), 1e-12, 1 - 1e-12)
    curvature = a / mode**2 + b / (1 - mode)**2 + c * (retention / (1 - retention * mode))**2
    radius = 14 / np.sqrt(curvature)
    lo, hi = np.maximum(0, mode - radius), np.minimum(1, mode + radius)
    half = (hi - lo) / 2
    q = (lo + hi)[:, None] / 2 + half[:, None] * NODES
    log_density = (
        a * np.log(q) + b * np.log1p(-q) + c * np.log1p(-retention[:, None] * q)
        + l2 * np.log(retention)[:, None] + np.log(half[:, None] * WEIGHTS)
    )
    marginal = logsumexp(log_density, axis=1)
    return marginal, q, np.exp(log_density - marginal[:, None])


def predictions(counts, centered, absolute):
    """Fit the assay center using only its two early clocks, then forecast each gene."""
    counts = np.asarray(counts)
    centered, absolute = np.asarray(centered), np.asarray(absolute)
    if counts.ndim != 2 or counts.shape[1] != 4 or counts.shape[0] == 0:
        raise ValueError("Expected labeled and total counts for two early time points")
    if centered.shape != (len(counts),) or absolute.shape != (len(counts),):
        raise ValueError("Historical rows must align with the observed genes")
    l0, n0, l2, n2 = counts.T
    if (not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts % 1)
        or np.any(l0 > n0) or np.any(l2 > n2) or not np.isfinite(centered).all()
        or not np.isfinite(absolute).all() or np.any(absolute <= 0)):
        raise ValueError("Nonphysical count or prior rate")
    p0, p2 = (l0 + .5) / (n0 + 1), (l2 + .5) / (n2 + 1)
    eligible = (n0 >= 20) & (n2 >= 20)
    if not eligible.any():
        raise ValueError("No assay genes with both registered early counts")
    center = np.clip(np.median(np.log(p0[eligible] / p2[eligible])) / 2, RATES[0], RATES[-1])
    centers = {"early/power0": np.full(len(counts), center),
               "early/power0.5": center * np.exp(.5 * np.clip(centered, -12, 12)),
               "absolute/power1": absolute}
    log_rates = np.log(RATES)
    out = {"persistence": p2, "exponential": np.clip(p2**2 / p0, 0, 1),
           "published": p2 * np.exp(-2 * absolute)}
    for gene, (a, n, b, m) in enumerate(counts):
        marginal, q0, mass = conditional_grid(a, n, b, m, RETENTION)
        future = q0 * RETENTION[:, None]**2
        order = np.argsort(future, axis=None)
        ordered = future.ravel()[order]
        mean_given_rate = (future * mass).sum(axis=1)
        for label, rate in centers.items():
            source, power = label.split("/")
            for width in (.35, .75, 1.5):
                log_prior = -.5 * ((log_rates - np.log(rate[gene])) / width)**2
                log_weight = marginal + log_prior
                probability = np.exp(log_weight - logsumexp(log_weight))
                weights = (mass * probability[:, None]).ravel()[order]
                median = ordered[np.searchsorted(np.cumsum(weights), .5)]
                for statistic, value in (("mean", probability @ mean_given_rate), ("median", median)):
                    key = f"{source}/width{width}/{power}/{statistic}"
                    if key not in out:
                        out[key] = np.empty(len(counts))
                    out[key][gene] = value
    return out
