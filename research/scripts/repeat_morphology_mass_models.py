"""Model cell mass as the product of projected area and dry mass per unit area."""

import numpy as np
from repeat_morphology_mass_source import hash_id
from scipy.optimize import lsq_linear

GROUPS = ["site", "date", "drug", "dose_uM", "well"]


def balanced(frame):
    """Apply the registered hierarchy independently of the number of segmented cells."""
    weights = np.ones(len(frame))
    for k, field in enumerate(GROUPS):
        parents = GROUPS[:k]
        count = (
            frame.groupby(parents, sort=False)[field].transform("nunique").to_numpy()
            if parents
            else frame[field].nunique()
        )
        weights /= count
    weights /= frame.groupby(GROUPS, sort=False)["site"].transform("size").to_numpy()
    return weights


def reference_rows(frame, idx, cap=1536):
    from itertools import zip_longest

    def alternate(block, col):
        if col == len(GROUPS):
            return sorted(block.index, key=lambda i: hash_id(frame.track_id[i]))
        children = [
            alternate(g, col + 1) for _, g in block.groupby(GROUPS[col], sort=True)
        ]
        return [i for window in zip_longest(*children) for i in window if i is not None]

    return np.asarray(alternate(frame.iloc[idx], 0)[:cap], int)


def slope(times, values):
    centered = times - times.mean(1, keepdims=True)
    return (centered * values).sum(1) / (centered * centered).sum(1)


def features(frame):
    def series(col):
        return frame[[f"{col}{i}" for i in range(5)]].to_numpy(dtype=float)

    t = series("time")
    m, a = np.log2(series("mass")), np.log2(series("area"))
    density = m - a
    x, y = series("x"), series("y")
    dx, dy = x - x[:, :1], y - y[:, :1]
    distance = np.hypot(dx, dy)
    step = np.hypot(np.diff(dx), np.diff(dy))
    path = step.sum(1)
    mobility = np.tanh(distance[:, -1] / np.sqrt(np.exp2(a[:, -1])))

    def describe(q):
        return np.column_stack(
            [
                q,
                np.diff(q),
                slope(t, q),
                slope(t[:, :3], q[:, :3]),
                slope(t[:, -3:], q[:, -3:]),
            ]
        )

    context = np.column_stack(
        [
            t,
            frame.decision_hours,
            np.log10(frame.dose_uM),
            frame.site == "York",
            frame.drug == "doxorubicin",
        ]
    )
    mass = np.column_stack([context, describe(m)])
    full = np.column_stack(
        [
            mass,
            describe(a),
            describe(density),
            dx,
            dy,
            step,
            distance[:, -1],
            path,
            distance[:, -1] / np.maximum(path, 1e-12),
            mobility,
        ]
    )
    if not np.isfinite(full).all() or np.any(np.diff(t, axis=1) <= 0):
        raise ValueError("Invalid measured early trajectory")
    return {
        "full": full,
        "mass": mass,
        "times": t,
        "log_mass": m,
        "log_area": a,
        "distance": distance,
        "mobility": mobility,
        "site": frame.site.to_numpy(),
        "drug": frame.drug.to_numpy(),
    }


def weighted_median(values, w):
    idx = np.argsort(values, kind="stable")
    k = np.searchsorted(np.cumsum(w[idx]), w.sum() / 2)
    return values[idx[min(k, len(idx) - 1)]]


def reference_state(q, design, train, weights):
    sites, drugs = design["site"], design["drug"]
    reference = np.empty(len(q))
    for site, drug in sorted(set(zip(sites, drugs, strict=True))):
        source = (sites[train] == site) & (drugs[train] == drug)
        if not source.any():
            source = sites[train] == site
        if not source.any():
            source = np.ones(len(train), bool)
        reference[(sites == site) & (drugs == drug)] = weighted_median(
            q[train[source], -1], weights[source]
        )
    return reference


def physical_growth(design, train, labels, query, weights, mode="full"):
    time = design["times"]
    mass, area = design["log_mass"], design["log_area"]
    channels = {
        "full": (area, mass - area),
        "no_motion": (area, mass - area),
        "no_area": (mass - area,),
        "no_density": (area,),
        "mass_only": (mass,),
    }[mode]
    columns, lower, upper = [np.ones(len(time))], [-2], [2]
    for channel in channels:
        reference = reference_state(channel, design, train, weights)
        columns.extend((slope(time, channel), reference - channel[:, -1]))
        lower.extend((0, 0))
        upper.extend((6, 1))
    if mode not in ("no_motion", "mass_only"):
        columns.append(design["mobility"])
        lower.append(-1)
        upper.append(1)
    x = np.column_stack(columns)
    robust = np.ones(len(train))
    for _ in range(8):
        scale = np.sqrt(weights * robust)
        coef = lsq_linear(
            x[train] * scale[:, None],
            labels * scale,
            bounds=(lower, upper),
            method="bvls",
        ).x
        robust = 0.25 / np.maximum(np.abs(labels - x[train] @ coef), 0.25)
    return np.clip(x[query] @ coef, -6, 6)


def fixed_controls(design):
    t, m = design["times"], design["log_mass"]
    v = slope(t, m)
    early, late = slope(t[:, :3], m[:, :3]), slope(t[:, -3:], m[:, -3:])
    horizon = 8 - t[:, -1]
    out = {
        "unchanged": np.zeros(len(t)),
        "recent": late * horizon,
        "acceleration": late * horizon + 0.5 * (late - early) * horizon**2,
    }
    for hours in (0.25, 0.5, 1, 2, 4, 6):
        out[f"persist_{hours}h"] = np.minimum(hours, horizon) * v
    return {k: np.clip(v, -6, 6) for k, v in out.items()}
