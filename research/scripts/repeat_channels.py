"""Reconstruct missing isotopologues from a reference spectrum and paired chemical anchors."""

import numpy as np
from scipy.optimize import brentq, minimize


def unit(x):
    v = np.maximum(np.asarray(x, float), 0)
    return v / v.sum() if v.sum() > 1e-14 else np.full(len(v), 1 / len(v))


def transport(p, n):
    """Split label mass between adjacent bins at the same fractional carbon count."""
    p = np.asarray(p, float)
    position = np.clip(np.arange(1, len(p) + 1) * n / len(p) - 1, 0, n - 1)
    left = position.astype(int)
    frac = position - left
    return np.bincount(left, p * (1 - frac), minlength=n) + np.bincount(
        np.minimum(n - 1, left + 1), p * frac, minlength=n
    )


def tilt(c, zero):
    n = len(c) - 1
    if zero >= 1:
        return unit(c[1:])
    counts = np.arange(len(c))

    def distribution(b):
        power = b * counts
        return unit((c + 1e-9) * np.exp(power - power.max()))

    lo, hi = -35.0, 35.0
    b = (
        lo
        if zero >= distribution(lo)[0]
        else (
            hi
            if zero <= distribution(hi)[0]
            else brentq(lambda x: distribution(x)[0] - zero, lo, hi)
        )
    )
    return unit(distribution(b)[-n:])


def chart(target, anchors):
    c = np.asarray(target["reference"])
    z = target["zero"]
    q = unit(c[1:])
    n = len(q)
    if not anchors:
        raise ValueError("Provide at least one measured anchor")
    projected_control = np.array(
        [transport(unit(x["reference"][1:]), n) for x in anchors]
    )
    projected_treated = np.array(
        [transport(unit(x["observed"][1:]), n) for x in anchors]
    )
    difference = projected_treated - projected_control
    shape_distance = np.abs(projected_control - q).sum(axis=1) / 2
    zero_shift = z - c[0]
    distance = shape_distance + 0.5 * np.array(
        [abs(x["zero"] - x["reference"][0] - zero_shift) for x in anchors]
    )
    same_class = np.array([x["class"] == target["class"] for x in anchors])
    same_skeleton = np.array([x["skeleton"] == target["skeleton"] for x in anchors])
    same_size = np.array([len(x["reference"]) == len(c) for x in anchors])
    chem = (1 + 6 * same_class + 55 * same_skeleton) * (1 + 2 * same_size)
    generic_weight = unit(np.exp(-4 * distance))
    local_weight = unit(chem * np.exp(-4 * distance))
    log_difference = np.log((projected_treated + 0.005) / (projected_control + 0.005))

    def adjusted(w):
        return unit(q + w @ difference), unit(
            np.maximum(q, 0.0001) * np.exp(w @ log_difference)
        )

    add, log = adjusted(local_weight)
    plain, plain_log = adjusted(generic_weight)
    nearest = np.argmin(distance)
    chemical = np.argmax(chem * np.exp(-4 * distance))
    generic = {
        "dilution": q,
        "uniform": np.ones(n) / n,
        "mass_weighted": unit(np.arange(1, n + 1)),
        "tilt": tilt(c, z),
        "neighbor_shape": projected_treated[nearest],
        "chemical_shape": projected_treated[chemical],
        "neighbor_change": unit(q + difference[nearest]),
        "chemical_change": unit(q + difference[chemical]),
        "global_add": unit(q + difference.mean(0)),
        "global_log": unit(np.maximum(q, 0.0001) * np.exp(log_difference.mean(0))),
        "kernel_add": plain,
        "kernel_log": plain_log,
        "half_tilt_dilution": (q + tilt(c, z)) / 2,
        "chemical_equal_mix": unit(0.5 * q + 0.25 * add + 0.25 * log),
    }
    # Ordinary multioutput ridge on projected control spectra and M+0 shifts, with an intercept.
    # This alternative can learn smooth corrections across pool shapes without pathway labels.
    features = np.c_[
        projected_control, [x["zero"] - x["reference"][0] for x in anchors]
    ]
    center = features.mean(0)
    dx = features - center
    for pen in (0.03, 0.3, 3.0):
        beta = np.linalg.solve(
            dx.T @ dx + pen * np.eye(n + 1), dx.T @ (difference - difference.mean(0))
        )
        generic[f"ridge_{pen}"] = unit(
            q + difference.mean(0) + (np.r_[q, zero_shift] - center) @ beta
        )
    candidates = {}
    for blend in (0.0, 0.5, 1.0):
        for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
            key = f"{blend}/{strength}"
            candidates[key] = unit(
                q * (1 - strength) + strength * ((1 - blend) * add + blend * log)
            )
    return generic, candidates, (plain, plain_log)


def predict(panel, anchors, held):
    if set(anchors) & set(held) or len(anchors) < 3:
        raise ValueError(
            "Need disjoint held analytes and at least three measured calibrators"
        )
    losses = {}
    loox = []
    truths = []
    for name in anchors:
        row = panel[name]
        ref, variants, _ = chart(row, [panel[a] for a in anchors if a != name])
        y = unit(row["observed"][1:])
        for label, v in variants.items():
            losses[label] = losses.get(label, 0) + (1 - row["zero"]) * abs(v - y).sum()
        keys = sorted(ref)
        loox.append(np.stack([v * (1 - row["zero"]) for v in (ref[k] for k in keys)]))
        truths.append(y * (1 - row["zero"]))
    setting = min(losses, key=losses.get)
    independent = np.concatenate(loox, axis=1)
    measured = np.concatenate(truths)

    # Tune mixing weights using genuine leave-one-anchor-out predictions only.
    def objective(w):
        return np.sqrt((w @ independent - measured) ** 2 + 1e-10).sum() / len(
            anchors
        ) + 0.001 * (w @ w)

    fit = minimize(
        objective,
        np.ones(len(keys)) / len(keys),
        method="SLSQP",
        bounds=[(0, 1)] * len(keys),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    w = unit(fit.x)
    chosen = min(
        keys, key=lambda k: float(abs(independent[keys.index(k)] - measured).sum())
    )
    nearest = min(
        [
            "neighbor_change",
            "chemical_change",
            "neighbor_shape",
            "chemical_shape",
            "kernel_add",
            "kernel_log",
        ],
        key=lambda k: float(abs(independent[keys.index(k)] - measured).sum()),
    )
    forecasts = {}
    for name in held:
        r = panel[name]
        ref, can, abl = chart(r, [panel[a] for a in anchors])
        blend, strength = map(float, setting.split("/"))
        q = ref["dilution"]
        ref["tuned_mix"] = sum(v * ref[k] for v, k in zip(w, keys))
        ref["chosen_comparator"] = ref[chosen]
        ref["tuned_neighbor"] = ref[nearest]
        ref["no_chemistry"] = unit(
            (1 - strength) * q + strength * ((1 - blend) * abl[0] + blend * abl[1])
        )
        ref["pathway_transfer"] = can[setting]
        forecasts[name] = {
            k: np.r_[r["zero"], (1 - r["zero"]) * v].tolist() for k, v in ref.items()
        }
        forecasts[name]["full_control"] = r["reference"]
    return forecasts, {
        "candidate": setting,
        "comparator": chosen,
        "neighbor": nearest,
        "stack": dict(zip(keys, w.tolist())),
    }
