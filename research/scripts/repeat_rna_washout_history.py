"""Use historical RNA decay measurements to estimate an effective labeling delay."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from repeat_rna_binomial_decay import RATES

NOMINEE = "effective/width0.75/median"


def retention(hours, rates, clearance):
    """Normalized mature label from a decaying precursor, including coincident rates."""
    rates = np.asarray(rates, float)
    if hours < 0 or np.any(rates <= 0) or not np.isfinite(rates).all() or not clearance > 0:
        raise ValueError("Positive rates and nonnegative time are required")
    if np.isposinf(clearance):
        return np.exp(-hours * rates)
    difference = np.abs(rates - clearance)
    slower = np.minimum(rates, clearance)
    integral = np.divide(-np.expm1(-hours * difference), difference,
                         out=np.full_like(rates, float(hours)), where=difference > 0)
    return np.exp(-hours * slower) * (1 + slower * integral)


def calibrate(observed_loss, rates, mode):
    """Estimate at most one free scale from paired early losses in reference genes."""
    if len(rates) == 0 or np.shape(observed_loss) != np.shape(rates):
        raise ValueError("Calibration requires aligned historical reference genes")
    if mode not in ("effective", "instant", "scale_0.5", "scale_2"):
        raise ValueError("Unknown clearance policy")
    scale = {"scale_0.5": .5, "scale_2": 2.}.get(mode, 1.)
    def discrepancy(clearance, factor):
        return float(np.median(observed_loss + np.log(retention(2., rates * factor, clearance))))

    if mode == "instant" or (mode == "effective" and discrepancy(np.inf, 1.) >= 0):
        # With instantaneous clearance the loss is exactly 2*k*scale.
        bounded = np.clip(np.median(observed_loss / (2 * rates)), .01, 20.)
        return np.inf, float(bounded), "instant"
    slow, fast = np.log(2) / 16, np.log(2) / .025
    if discrepancy(slow, scale) <= 0:
        return slow, scale, "slow_boundary"
    if discrepancy(fast, scale) >= 0:
        return fast, scale, "fast_boundary"
    h = brentq(lambda value: discrepancy(value, scale), slow, fast)
    return h, scale, "interior"


def forecast(counts, rate, scale, clearance, width):
    """Marginalize the gene's unknown mature decay rate on the fixed log grid."""
    a, n, b, m = np.asarray(counts).T
    p0, p2 = (a + .5) / (n + 1), (b + .5) / (m + 1)
    v0, v2 = (1-p0) / ((n+1)*p0), (1-p2) / ((m+1)*p2)
    d = np.log(p0 / p2)
    s2, s4 = retention(2, RATES, clearance), retention(4, RATES, clearance)
    delta = d[:, None] + np.log(s2)
    v = v0 + v2
    log_posterior = (
        -.5 * ((np.log(RATES) - np.log(rate * scale)[:, None]) / width)**2
        - .5 * delta**2 / v[:, None]
    )
    weight = np.exp(log_posterior - logsumexp(log_posterior, axis=1, keepdims=True))
    future = np.clip(p2[:, None] * np.exp((v2/v)[:, None] * delta) * (s4/s2), 0, 1)
    order = np.argsort(future, axis=1)
    crossing = (np.cumsum(np.take_along_axis(weight, order, axis=1), axis=1) < .5).sum(axis=1)
    rows = np.arange(len(counts))
    return {"median":future[rows,order[rows,crossing]], "mean":(weight*future).sum(axis=1)}


def development(counts, rate, coverage, folds):
    counts, rate, coverage, folds = map(np.asarray, (counts, rate, coverage, folds))
    if counts.ndim != 2 or counts.shape[1] != 4 or any(x.shape != (len(counts),) for x in (rate,coverage,folds)):
        raise ValueError("Mature counts, rates and fold assignment must align")
    a, n, b, m = counts.T
    if (not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1).any()
            or (a>n).any() or (b>m).any() or not np.isfinite(rate).all() or (rate<=0).any()):
        raise ValueError("Invalid physical measurements")
    observed = np.log(((a+.5)/(n+1)) / ((b+.5)/(m+1)))
    output, fits = {}, {}
    for k in sorted(set(folds)):
        query = folds == k
        fit = (~query) & (coverage == 2) & (n >= 100) & (m >= 100)
        if fit.sum() < 20:
            raise ValueError("Too few historical reference genes to identify a delay")
        for mode in ("effective","instant","no_identity","scale_0.5","scale_2"):
            # The no-identity control retains the distribution of historical rates.
            h, scale, boundary = calibrate(observed[fit],rate[fit],
                                           "effective" if mode == "no_identity" else mode)
            center = np.full(query.sum(),np.median(rate[fit])) if mode == "no_identity" else rate[query]
            profile = {}
            for half in (.025,.25,.5,1.,2.,4.,8.,16.):
                loss = observed[fit] + np.log(retention(2.,rate[fit]*scale,np.log(2)/half))
                profile[str(half)] = float(np.median(loss))
            fits[f"{k}/{mode}"] = {"reference_genes":int(fit.sum()),"scale":scale,"boundary":boundary,
                                   "half_life_hours":float(np.log(2)/h),"median_log_residual_profile":profile}
            for width in (.35,.75,1.5):
                for stat,values in forecast(counts[query],center,scale,h,width).items():
                    output.setdefault(f"{mode}/width{width}/{stat}",np.full(len(rate),np.nan))[query]=values
    return output,fits
