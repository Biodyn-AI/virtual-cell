"""Interpolate a measured viability curve with one or two cell-population potencies."""

import numpy as np
from scipy.special import logsumexp
from repeat_drug_dose import hill_basis


def _conditional_center(basis, neighbors, noise):
    """Fit common upper and lower viability as in the original single-Hill baseline."""
    visible = basis[:, :, [0, 1, 3, 4]]
    low = (noise / .65)**2
    high = (noise / .13)**2
    total = 4 + low + high
    h = visible.sum(axis=2) + high
    hh = (visible**2).sum(axis=2) + high
    y = neighbors.sum(axis=1)[:, None] + high
    hy = (visible * neighbors[:, None, :]).sum(axis=2) + high
    amplitude = np.clip((hy-h*y/total)/np.maximum(hh-h*h/total, 1e-8), 0., 1.7)
    bottom = (y-h*amplitude)/total
    residual = neighbors[:, None, :] - bottom[:, :, None] - amplitude[:, :, None]*visible
    energy = (residual**2).sum(axis=2) + low*bottom**2 + high*(bottom+amplitude-1)**2
    return bottom+amplitude*basis[:, :, 2], -.5*energy/noise**2


def _summaries(center, log_weight):
    weights = np.exp(log_weight-logsumexp(log_weight, axis=1, keepdims=True))
    order = np.argsort(center, axis=1)
    cdf = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    median_index = order[np.arange(len(center)), (cdf >= .5).argmax(axis=1)]
    return (center*weights).sum(axis=1), center[np.arange(len(center)), median_index]


def infer(doses, neighbors, *, separations=(0., .25, .50), noise=.10):
    """Return conditional means and medians using only the four observed neighboring doses.

    Potency separation is a fraction of the observed log-dose span. The single-
    and two-population families each get half the prior mass when both exist.
    The mixture weights describe alternative interpolating shapes. Four noisy
    neighbors alone cannot identify physical cell subpopulations.
    """
    doses, neighbors = np.asarray(doses), np.asarray(neighbors)
    if (doses.ndim != 2 or doses.shape[1] != 5 or neighbors.shape != (len(doses), 4)
            or not np.isfinite(doses).all() or not np.isfinite(neighbors).all()
            or np.any(np.diff(doses, axis=1) <= 0) or not np.isfinite(noise) or noise <= 0):
        raise ValueError("Expected five ordered concentrations and four finite responses per row")
    if not separations or separations[0] != 0 or any(not np.isfinite(g) or g <= 0 for g in separations[1:]):
        raise ValueError("Start with a zero separation followed by positive separations")
    scaled = (doses-doses[:, :1])/(doses[:, -1:]-doses[:, :1])
    outputs = {key:np.empty(len(doses)) for key in ("mean","median","single_mean","single_median","two_fraction")}
    mixtures = 3*(len(separations)-1)
    for start in range(0, len(doses), 32):
        rows = slice(start, start+32)
        t, y = scaled[rows], neighbors[rows]
        center, weight = _conditional_center(hill_basis(t), y, noise)
        outputs["single_mean"][rows], outputs["single_median"][rows] = _summaries(center, weight)
        centers, weights = [center], [weight]
        for gap in separations[1:]:
            sensitive, resistant = hill_basis(t+gap/2), hill_basis(t-gap/2)
            for fraction in (.25, .5, .75):
                mixed = (1-fraction)*sensitive + fraction*resistant
                estimate, log_weight = _conditional_center(mixed, y, noise)
                centers.append(estimate)
                weights.append(log_weight-np.log(mixtures))
        combined = np.column_stack(weights)
        outputs["mean"][rows], outputs["median"][rows] = _summaries(np.column_stack(centers), combined)
        # This is the weight of all two-potency shapes, conditional on the visible measurements.
        outputs["two_fraction"][rows] = -np.expm1(logsumexp(weight, axis=1)-logsumexp(combined, axis=1))
    return outputs
