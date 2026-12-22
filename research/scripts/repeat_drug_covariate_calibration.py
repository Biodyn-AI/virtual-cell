"""Estimate assay-specific predictive intervals with outcome-free calibration weights."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def density_weights(source, target, source_mass, target_mass, fraction):
    """Tilt calibration mass toward the receiving assay's observed curve features."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    left, right = np.asarray(source_mass, float), np.asarray(target_mass, float)
    if (source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]
            or left.shape != (len(source),) or right.shape != (len(target),)
            or not len(left) or not len(right) or not 0 <= fraction <= 1
            or not all(np.isfinite(v).all() for v in (source, target, left, right))
            or np.any(left <= 0) or np.any(right <= 0)):
        raise ValueError("Expected finite curve features and strictly positive sampling masses")
    left, right = left/left.sum(), right/right.sum()
    # Robust scaling is learned in the calibration population and reused on receiving rows.
    center = np.median(source, axis=0)
    iqr = np.percentile(source, 75, axis=0) - np.percentile(source, 25, axis=0)
    scale = np.where(iqr > 1e-8, iqr, np.maximum(source.std(0), .01))
    x = np.clip((np.vstack((source, target)) - center)/scale, -3., 3.)
    labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    # Equal class mass makes the fitted odds approximate a density ratio.
    model = LogisticRegression(C=.25, solver="lbfgs", max_iter=500, tol=1e-9)
    model.fit(x, labels, sample_weight=np.r_[left, right] * len(source))
    odds = np.exp(np.clip(model.decision_function(x[:len(source)]), np.log(.25), np.log(4.)))
    shifted = left * odds
    return (1.-fraction)*left + fraction*shifted/shifted.sum()


def calibrate_quantiles(source, target, observed, weights, levels):
    """Map the weighted calibration residual distribution to the target's asymmetric spread."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    y, weights, levels = [np.asarray(v, float) for v in (observed, weights, levels)]
    if (source.shape != (len(y),5) or target.ndim != 2 or target.shape[1] != 5
            or weights.shape != y.shape or y.ndim != 1 or not len(y) or levels.shape != (5,)
            or np.any(weights <= 0) or (np.diff(source, axis=1) < 0).any() or (np.diff(target, axis=1) < 0).any()
            or np.any(np.diff(levels) <= 0) or levels[0] <= 0 or levels[-1] >= 1
            or not all(np.isfinite(v).all() for v in (source,target,y,weights,levels))):
        raise ValueError("Expected ordered finite quantiles and positive calibration weights")
    delta = y - source[:,2]
    spread = np.where(delta < 0, source[:,2]-source[:,0], source[:,4]-source[:,2])
    relative = delta / np.maximum(spread, 1e-8)
    order = np.argsort(relative, kind="stable")
    mass = weights[order]
    probabilities = (np.cumsum(mass)-.5*mass)/mass.sum()
    shifts = np.interp(levels, probabilities, relative[order])
    lower = np.maximum(target[:,2]-target[:,0], 1e-8)[:,None]
    upper = np.maximum(target[:,4]-target[:,2], 1e-8)[:,None]
    return target[:,2,None] + shifts*np.where(shifts<0, lower, upper)
