"""Issue protein label-retention forecasts from early samples and a neuronal reference."""

import argparse
import json
from pathlib import Path

import numpy as np

PRIMARY = "historical_curvature_dilution"
SECONDARY = "local_calibrated_curvature_dilution"


def site_prior(ref, frame):
    earlier, later = ref["early"], ref["late"]
    q0, q1 = np.nanmean(earlier, axis=1), np.nanmean(later, axis=1)
    log0 = np.log(np.clip(q0, 0.001, 0.999))
    log1 = np.log(np.clip(q1, 0.001, 0.999))
    exponent = np.clip(log1 / log0, 1, 8)
    global_e = np.median(exponent[(q0 >= 0.02) & (q0 <= 0.98)])
    var = np.nanvar(np.log(np.clip(earlier, 0.001, 1)), axis=1) + np.nanvar(
        np.log(np.clip(later, 0.001, 1)), axis=1
    )
    count = (np.isfinite(earlier) & np.isfinite(later)).sum(1)
    weight = count * log0**2 / (log0**2 + 0.1**2 + var)
    e_hist = (3 * global_e + weight * exponent) / (3 + weight)
    indices = {k: i for i, k in enumerate(ref["gene"])}
    ix = np.array([indices.get(g, -1) for g in frame["gene"]])
    matched = ix >= 0
    q = np.clip(np.nanmean(frame["early"], axis=1), 0.001, 1)
    # Summarize repeated accessions within gene so they get one vote on the lab-wide rate.
    estimates = -np.log(q[matched]) / 6 + log0[ix[matched]] / 12
    genes = frame["gene"][matched]
    dilution = (
        np.median([np.median(estimates[genes == g]) for g in np.unique(genes)])
        if matched.any()
        else 0
    )
    dilution = np.clip(dilution, 0, np.log(2) / 12)
    return np.where(matched, e_hist[ix], global_e), dilution, float(global_e), matched


def issue(ref, frame):
    q = np.nanmean(frame["early"], axis=1)
    e, d, population_e, matched = site_prior(ref, frame)
    intrinsic = np.minimum(1, q * np.exp(6 * d))
    out = {
        PRIMARY: np.exp(-24 * d) * intrinsic**e,
        "curvature_without_dilution": q**e,
        "curvature_without_gene_match": np.exp(-24 * d) * intrinsic**population_e,
        "single_exponential": q**4,
    }
    meta = dict(
        additional_loss_per_hour=float(d),
        global_exponent=population_e,
        reference_matched=int(matched.sum()),
        issued_with_early=len(q),
    )
    return out, meta


def correct(q, base, late, mask):
    use = mask & np.isfinite(late)
    x = np.column_stack((q, base))
    dev = x[use].std(0)
    x = (x - x[use].mean(0)) / np.where(dev > 1e-8, dev, 1)
    residual = late[use] - base[use]
    offset = residual.mean()
    slope = np.linalg.solve(
        x[use].T @ x[use] + np.eye(2) * (0.05 * use.sum()),
        x[use].T @ (residual - offset),
    )
    return np.clip(base + offset + x @ slope, 0, 1)


def issue_bank(root, site, budget):
    with (
        np.load(root / "neurons.npz") as reference,
        np.load(
            root / f"{site}_{'blind' if budget=='primary' else 'local'}.npz"
        ) as frame,
    ):
        forecasts, meta = issue(reference, frame)
        held = ~frame["anchor"]
        anchors = np.array([], dtype=str)
        if budget == "secondary":
            q = np.nanmean(frame["early"], axis=1)
            raw = frame["late_cal"]
            measured = np.isfinite(raw).any(1)
            assert not measured[held].any()
            y = np.full(len(q), np.nan)
            y[measured] = np.nanmean(raw[measured], axis=1)
            anchors = frame["ids"][measured]
            # Keep each uncalibrated forecast as an explicit comparator.
            for k, base in list(forecasts.items()):
                name = SECONDARY if k == PRIMARY else "local_calibrated_" + k
                forecasts[name] = correct(q, base, y, measured)
        path = root / "project"
        path.mkdir(exist_ok=True)
        np.savez_compressed(
            path / f"{site}_{budget}.npz",
            ids=frame["ids"][held],
            anchors=anchors,
            names=np.array(list(forecasts)),
            values=np.column_stack(list(forecasts.values()))[held],
        )
        (path / f"{site}_{budget}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(site, budget, meta, "held", held.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("budget", choices=("primary", "secondary"))
    args = p.parse_args()
    for site in ("dalian", "munich"):
        issue_bank(args.root, site, args.budget)
