"""Forecast extracellular nutrients from early replicates, optionally with a completed control series."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _fits(levels, coordinate):
    centered = coordinate - coordinate.mean()
    center_value = levels.mean(axis=-1)
    slope = np.sum(levels * centered, axis=-1) / np.dot(centered, centered)
    residual = levels - center_value[..., None] - slope[..., None] * centered
    return center_value, slope, residual


def _shrink(replicate_values, sampling_variance):
    between = np.var(replicate_values, ddof=1)
    weight = max(0., 1 - sampling_variance / between) if between > 0 else 0.
    center = np.mean(replicate_values)
    return center + weight * (replicate_values - center)


def early_curves(levels, times, growth):
    """Rows are replicate cultures, with three completed clocks and two future clocks."""
    times, levels = np.asarray(times, dtype=float), np.asarray(levels, dtype=float)
    if (times.shape != (5,) or levels.ndim != 2 or levels.shape[1] != 3 or levels.shape[0] < 2
            or not np.all(np.diff(times) > 0) or not np.isfinite(levels).all()
            or not np.isfinite(times).all() or not np.isfinite(growth) or growth < 0):
        raise ValueError("Need three observed and two future clocks, at least two finite replicate series and nonnegative growth")
    curves = {"persistence": np.repeat(levels[:, -1:], 2, axis=1)}
    for label, rate in (("linear", 0.), ("growth", growth)):
        age = times - times[0]
        coordinate = np.expm1(age * rate) / rate if rate else age
        early = coordinate[:3]
        ahead = coordinate[3:] - early.mean()
        center, slopes, residual = _fits(levels, early)
        curves[label] = center[:, None] + slopes[:, None] * ahead
        curves["shared_slope_" + label] = center[:, None] + slopes.mean() * ahead
        curves["pooled_" + label] = np.broadcast_to(center.mean() + slopes.mean() * ahead, (len(center), 2))
        if label == "growth":
            # Three early clocks give one residual degree of freedom for each separate slope/intercept.
            noise = np.square(residual).sum() / len(center)
            centers = _shrink(center, noise / len(early))
            partial_slopes = _shrink(slopes, noise / np.sum((early - early.mean()) ** 2))
            curves["replicate_shrinkage"] = centers[:, None] + partial_slopes[:, None] * ahead
    return {k: np.maximum(0, v) for k, v in curves.items()}


def forecasts(recipient, control, times, growth):
    """Return analyte × replicate × clock predictions. Only the control includes its later measurements."""
    recipient, control = np.asarray(recipient, dtype=float), np.asarray(control, dtype=float)
    times = np.asarray(times, dtype=float)
    if (recipient.ndim != 3 or recipient.shape[2] != 3 or control.shape != (*recipient.shape[:2], 5)
            or not np.isfinite(control).all()):
        raise ValueError("Recipient must contain only three early clocks and match the five-clock control panel")
    early = [early_curves(levels, times, growth) for levels in recipient]
    records = {k: np.stack([v[k] for v in early]) for k in early[0]}
    _, control_slope, _ = _fits(control[..., :3], times[:3])
    _, receiver_slope, _ = _fits(recipient, times[:3])
    common = control_slope.mean(axis=1)
    consistent = (np.abs(common) > control_slope.std(axis=1, ddof=1) / np.sqrt(control.shape[1]))
    consistent &= np.all(control_slope * common[:, None] > 0, axis=1)
    factor = np.clip(np.median(receiver_slope.mean(axis=1)[consistent] / common[consistent]), 0, 2) if consistent.any() else 1.
    last = recipient[..., -1:]
    donor = control[..., 3:]
    donor_mean = donor.mean(axis=1, keepdims=True)
    donor_change = donor_mean - control[..., 2:3].mean(axis=1, keepdims=True)
    early_offset = (recipient - control[..., :3]).mean(axis=2, keepdims=True)
    records.update({
        "control": donor, "pooled_control": donor_mean, "last_offset": donor + last - control[..., 2:3],
        "mean_offset": donor + early_offset, "pooled_mean_offset": donor_mean + early_offset.mean(axis=1, keepdims=True),
        "control_change": last + donor_change, "exchange_scale": last + factor * donor_change,
        "pooled_exchange_scale": last.mean(axis=1, keepdims=True) + factor * donor_change,
    })
    return {k: np.maximum(0., np.broadcast_to(v, donor.shape)) for k,v in records.items()}, float(factor), int(consistent.sum())


def learn_mixture(predictions, observed, donors, methods):
    """Find convex MAE-minimizing weights on the specified complete donor conditions."""
    differences = np.concatenate([
        np.stack([(predictions[d][m] - observed[d]).ravel() for m in methods], axis=1)
        for d in donors])
    n, p = differences.shape
    eye = sparse.eye(n, format="csr")
    A = sparse.vstack([sparse.hstack([differences, -eye]), sparse.hstack([-differences, -eye])])
    fit = linprog(np.r_[np.zeros(p), np.ones(n) / n], A_ub=A, b_ub=np.zeros(2*n),
                  A_eq=sparse.csr_matrix(np.r_[np.ones(p), np.zeros(n)][None]),
                  b_eq=[1.], bounds=(0., None), method="highs")
    if not fit.success:
        raise ValueError(f"Could not fit donor mixture: {fit.message}")
    return fit.x[:p]
