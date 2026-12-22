"""Predict a masked MCF10A-GM dose from local anchors and historical same-drug curves."""

import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.isotonic import isotonic_regression


def curve(frame):
    v = frame.groupby("dose").gr.mean().sort_index()
    return np.log10(v.index.to_numpy(float)), v.to_numpy(float)


def interpolate(x, y, q):
    # Outside the historical dose range only the nearest measured response is available.
    return (
        PchipInterpolator(x, y)(np.clip(q, x[0], x[-1]))
        if len(x) > 2
        else np.interp(q, x, y)
    )


def linear_curvature(x, y, q, donor_x, donor_y, shift=0.0):
    linear = np.interp(q, x, y)
    at_q = interpolate(donor_x, donor_y, q + shift)
    at_anchors = interpolate(donor_x, donor_y, x + shift)
    return linear, at_q - np.interp(q, x, at_anchors)


def donor_consensus(donors):
    # Repeated instruments can report the same nominal dose with different precision.
    # Combine their continuous curves at common coordinates, retaining each actual dose.
    separate = [curve(g) for _, g in donors.groupby("repeat") if g.dose.nunique() >= 2]
    if not separate:
        raise ValueError("No complete same-drug donor dose interval")
    x = np.unique(np.concatenate([v[0] for v in separate]))
    y = np.median([interpolate(dx, dy, x) for dx, dy in separate], axis=0)
    return x, y


def select_shift(x, y, dx, dy):
    # Select a dose-axis shift from the observed response shape; a constant site offset is free.
    shifts = np.linspace(-1.0, 1.0, 17) * np.median(np.diff(x))
    penalty = []
    for shift in shifts:
        residual = y - interpolate(dx, dy, x + shift)
        penalty.append(
            np.mean(abs(residual - np.median(residual))) + 0.015 * abs(shift)
        )
    return float(shifts[np.argmin(penalty)])


def local_reliability(x, y, dx, dy, shifted):
    residuals, corrections = [], []
    for i in range(1, len(x) - 1):
        keep = np.arange(len(x)) != i
        shift = select_shift(x[keep], y[keep], dx, dy) if shifted else 0.0
        base, delta = linear_curvature(x[keep], y[keep], x[i : i + 1], dx, dy, shift)
        residuals.append(y[i] - base[0])
        corrections.append(delta[0])
    c = np.array(corrections)
    # The donor receives weight one half in the absence of local resolving power.
    prior = 0.03**2
    return float(np.clip((c @ residuals + prior * 0.5) / (c @ c + prior), 0, 1))


def hill(x, y, q, free_top):
    width = max(0.01, np.ptp(x))
    start = [np.clip(y[-1], -1.0, 1.0), np.median(x), 1.0]
    lo, hi = [-1.0, x[0] - width, 0.05], [2.0, x[-1] + width, 12.0]
    if free_top:
        start += [np.clip(y[0], -1.0, 2.0)]
        lo += [-1.0]
        hi += [2.0]

    def estimate(param, z):
        bottom, center, swing = param[:3]
        top = param[3] if free_top else 1.0
        return bottom + (top - bottom) * expit(-np.log(10) * swing * (z - center))

    fit = least_squares(
        lambda p: estimate(p, x) - y, start, bounds=(lo, hi), max_nfev=200
    )
    return estimate(fit.x, q)


def predict_interval(x, y, q, dx, dy):
    x, y, q, dx, dy = [np.asarray(v, float) for v in (x, y, q, dx, dy)]
    if (
        len(x) < 2
        or len(dx) < 2
        or x.shape != y.shape
        or dx.shape != dy.shape
        or not all(np.isfinite(v).all() for v in (x, y, q, dx, dy))
        or (np.diff(x) <= 0).any()
        or (np.diff(dx) <= 0).any()
    ):
        raise ValueError("Dose anchors and matched donor must be finite and ordered")
    if (q < x[0]).any() or (q > x[-1]).any():
        raise ValueError("Every query must be bracketed by observed local doses")
    base, delta = linear_curvature(x, y, q, dx, dy)
    k = select_shift(x, y, dx, dy)
    _, shifted = linear_curvature(x, y, q, dx, dy, k)
    donor = interpolate(dx, dy, q)
    shift_prediction = interpolate(dx, dy, q + k)
    residual = y - interpolate(dx, dy, x)
    iso = isotonic_regression(y, increasing=False)
    m = {
        "local_linear": base,
        "local_nearest": y[abs(q[:, None] - x).argmin(1)],
        "local_pchip": interpolate(x, y, q),
        "monotone_linear": np.interp(q, x, iso),
        "monotone_pchip": interpolate(x, iso, q),
        "natural_cubic": CubicSpline(x, y, bc_type="natural")(q),
        "donor": donor,
        "donor_plus_offset": donor + np.median(residual),
        "donor_shift_offset": shift_prediction
        + np.median(y - interpolate(dx, dy, x + k)),
        "donor_curvature": base + delta,
        "half_donor_curvature": base + 0.5 * delta,
        "local_weight_donor": base + local_reliability(x, y, dx, dy, False) * delta,
        "shifted_curvature": base + shifted,
        "local_weight_shifted": base + local_reliability(x, y, dx, dy, True) * shifted,
        "donor_plus_smooth_residual": donor + interpolate(x, residual, q),
        "hill_fixed_top": hill(x, y, q, False),
        "hill_four_parameter": hill(x, y, q, True),
        "linear_growth_exponent": np.exp2(
            np.interp(q, x, np.log2(np.maximum(1 + y, 0.001)))
        )
        - 1,
    }
    m["akima"] = Akima1DInterpolator(x, y)(q) if len(x) >= 4 else m["local_pchip"]
    span = np.median(np.diff(x))
    for width in (0.65, 1.3, 2.6):
        prior = np.mean(y)
        diff = (x[:, None] - x) / (span * width)
        cross = (q[:, None] - x) / (span * width)
        for noise in (0.02, 0.15):
            coef = np.linalg.solve(
                np.exp(-0.5 * diff**2) + noise**2 * np.eye(len(x)), y - prior
            )
            m[f"rbf_{width}_{noise}"] = prior + np.exp(-0.5 * cross**2) @ coef
    return m


def predict_curves(anchors, targets, donors):
    if {"gr", "count"} & set(targets):
        raise ValueError("Masked rows may not contain an outcome")
    if (
        set(anchors.site) != set(targets.site)
        or len(set(anchors.site)) != 1
        or set(donors.site) & set(targets.site)
    ):
        raise ValueError("Development donor and receiving experiment must be distinct")
    if (
        targets.source_row.duplicated().any()
        or (anchors.dose <= 0).any()
        or (targets.dose <= 0).any()
        or (donors.dose <= 0).any()
    ):
        raise ValueError("Require unique issued identifiers and positive doses")
    work = targets.reset_index(drop=True)
    records, predictors = [], {}
    for (drug, series), g in work.groupby(["drug", "repeat"], sort=False):
        same = anchors[anchors.drug.eq(drug)]
        one = same[same["repeat"].eq(series)]
        raw_donor = donors[donors.drug.eq(drug)]
        if len(raw_donor) < 2 or len(one) < 2:
            raise ValueError(f"Missing same-drug reference for {drug} in {series}")
        dx, dy = donor_consensus(raw_donor)
        q = np.log10(g.dose.to_numpy(float))
        x, y = curve(one)
        if set(x) & set(q):
            raise ValueError("A masked concentration already has a local outcome")
        candidates = {}
        for prefix, context in (("individual", one), ("pooled", same)):
            cx, cy = curve(context)
            bank = predict_interval(cx, cy, q, dx, dy)
            # Other donor acquisition profiles may differ in potency or maximal effect.
            options = []
            for _, dc in raw_donor.groupby("repeat"):
                xx, yy = curve(dc)
                if len(xx) < 2:
                    continue
                l = cy - interpolate(xx, yy, cx)
                options.append((np.mean(abs(l - np.median(l))), xx, yy))
            _, xx, yy = min(options, key=lambda t: t[0])
            base, delta = linear_curvature(cx, cy, q, xx, yy)
            bank["closest_donor_curvature"] = base + delta
            bank["closest_donor_shift"] = interpolate(xx, yy, q) + np.median(
                cy - interpolate(xx, yy, cx)
            )
            candidates.update({prefix + "/" + k: v for k, v in bank.items()})
        for name, value in candidates.items():
            predictors.setdefault(name, np.full(len(work), np.nan))[g.index] = value
        right = np.searchsorted(x, q)
        left = right - 1
        features = np.column_stack(
            [
                q,
                q - x[left],
                x[right] - q,
                y[left],
                y[right],
                np.interp(q, x, y),
                np.interp(q, dx, dy),
                np.interp(x[left], dx, dy),
                np.interp(x[right], dx, dy),
                np.log2(g.control / g.time0),
                np.log2(g.time0),
                np.full(len(q), len(x)),
                np.broadcast_to(np.array([len(raw_donor["repeat"].unique())]), len(q)),
                *[candidates[k] for k in sorted(candidates)],
            ]
        )
        records.extend(zip(g.index, features))
    matrix = np.array([v for _, v in sorted(records, key=lambda e: e[0])])
    if not np.isfinite(matrix).all() or not all(
        np.isfinite(v).all() for v in predictors.values()
    ):
        raise ValueError("A local dose curve yielded a nonfinite prediction")
    return work.source_row.to_numpy(), predictors, matrix
