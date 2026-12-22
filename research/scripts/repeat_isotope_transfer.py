"""Reconstruct missing isotopologue bins from unlabeled mass and paired control spectra."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom
from repeat_channels import chart, unit


def occupancy(reference, zero):
    """Independently remove or add labels to match the measured unlabeled fraction."""
    c = unit(reference)
    if not np.isfinite(zero) or not 0 <= zero <= 1 or len(c) < 2:
        raise ValueError(
            "Provide a measured unlabeled share and at least one labeled bin"
        )
    n = len(c) - 1
    k = np.arange(n + 1)
    if zero == 1:
        return np.r_[1.0, np.zeros(n)]
    if abs(c[0] - zero) < 1e-12:
        return c
    if zero > c[0]:
        keep = brentq(lambda p: c @ (1 - p) ** k - zero, 0, 1)
        kernel = binom.pmf(k[:, None], k[None, :], keep)
    else:
        add = 1 - (zero / c[0]) ** (1 / n)
        kernel = binom.pmf(k[:, None] - k[None, :], n - k[None, :], add)
    return np.r_[zero, (1 - zero) * unit((kernel @ c)[1:])]


def absolute_bins(row, anchors):
    """Transfer corrections at matching absolute labeled-carbon counts, with unsupported bins unchanged before closure."""
    c = unit(row["reference"])
    z = row["zero"]
    q = unit(c[1:])
    total = np.zeros(len(q))
    weight = np.zeros(len(q))
    for a in anchors:
        ar = unit(a["reference"])
        fraction = unit(ar[1:])
        changed = unit(a["observed"][1:])
        count = min(len(q), len(fraction))
        # Measure reference-shape similarity on absolute bins; longer tails stay distinct.
        distance = (
            abs(q[:count] - fraction[:count]).sum()
            + q[count:].sum()
            + fraction[count:].sum()
        ) / 2
        distance += 0.5 * abs((z - c[0]) - (a["zero"] - ar[0]))
        w = np.exp(-4 * distance)
        total[:count] += w * np.log(
            (changed[:count] + 0.005) / (fraction[:count] + 0.005)
        )
        weight[:count] += w
    correction = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)
    return np.r_[z, (1 - z) * unit(q * np.exp(correction))]


def fixed(row, anchors):
    absolute = absolute_bins(row, anchors)
    z = row["zero"]
    ref, _, _ = chart(row, anchors)
    generic = np.r_[z, (1 - z) * ref["kernel_log"]]
    direct = occupancy(row["reference"], z)
    return {
        "atom_occupancy": direct,
        "absolute_bin_log": absolute,
        "half_absolute_and_relative": (absolute + generic) / 2,
        "half_occupancy_and_relative": (direct + generic) / 2,
        "relative_bin_log": generic,
    }


def predict(panel, anchors, held):
    if len(anchors) < 3 or set(held) & set(anchors):
        raise ValueError("Need at least three disjoint observed anchors")
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    errors = np.zeros(len(weights))
    for name in anchors:
        r = panel[name]
        estimates = fixed(r, [panel[a] for a in anchors if a != name])
        y = unit(r["observed"])
        for j, w in enumerate(weights):
            pred = (
                w * estimates["absolute_bin_log"]
                + (1 - w) * estimates["relative_bin_log"]
            )
            errors[j] += abs(pred - y).sum()
    w = weights[int(errors.argmin())]
    out = {}
    for name in held:
        forecasts = fixed(panel[name], [panel[a] for a in anchors])
        forecasts["anchor_selected_bin_blend"] = (
            w * forecasts["absolute_bin_log"] + (1 - w) * forecasts["relative_bin_log"]
        )
        out[name] = forecasts
    return out, w


def study(source, destination):
    inputs, forecasts, truth = [
        json.loads((source / (f + ".json")).read_text())
        for f in ("inputs", "forecasts", "outcomes")
    ]
    sites = {}
    for site, entry in inputs.items():
        original = forecasts[site]
        preds, w = predict(entry["panel"], original["anchors"], original["held"])
        error = {}
        for name, all_keys in preds.items():
            kept = {k: np.asarray(p) for k, p in original["predictions"][name].items()}
            kept.update(all_keys)
            row = entry["panel"][name]
            if name not in truth[site]["panel"]:
                continue
            heavy = np.asarray(truth[site]["panel"][name])
            if (
                len(heavy) != len(row["reference"]) - 1
                or abs(sum(heavy) + row["zero"] - 1) > 0.02
            ):
                continue
            y = np.r_[row["zero"], (1 - row["zero"]) * unit(heavy)]
            error[name] = {k: float(abs(y - p).sum() / 2) for k, p in kept.items()}
        keys = sorted(next(iter(error.values())))
        loss = np.array([[v[k] for k in keys] for v in error.values()])
        avg = loss.mean(0)
        rng = np.random.default_rng(20261207)
        trials = loss[rng.integers(len(loss), size=(12000, len(loss)))].mean(1)
        comparisons = {}
        for k in preds[next(iter(preds))]:
            j = keys.index(k)
            rivals = np.arange(len(keys)) != j
            # Exclude the exact alias for the original kernel when evaluating the kernel as a control.
            if k == "relative_bin_log":
                rivals[keys.index("kernel_log")] = False
            gains = trials[:, rivals].min(1) - trials[:, j]
            comparisons[k] = dict(
                mean_tv=float(avg[j]),
                rank=int((avg < avg[j] - 1e-10).sum() + 1),
                gain=float(avg[rivals].min() - avg[j]),
                ci95=np.quantile(gains, [0.025, 0.975]).tolist(),
            )
        sites[site] = dict(
            held=len(loss),
            anchors=len(original["anchors"]),
            selected_absolute_weight=w,
            mean_tv=dict(zip(keys, avg.tolist())),
            best=keys[int(avg.argmin())],
            comparisons=comparisons,
            loss_by_pool=error,
        )
    destination.write_text(json.dumps(sites, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    study(a.source, a.destination)
