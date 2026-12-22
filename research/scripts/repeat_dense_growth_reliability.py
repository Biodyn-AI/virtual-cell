"""Test outcome-blind shrinkage of observed day-to-day growth curvature on historical laboratories."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

CLOCKS = [f"count{i}" for i in (0, 12, 24, 36, 48)]


def posterior_curvature(g, x):
    """Estimate a day-to-day change using paired early slopes and a shared physical-plate trend."""
    v = np.diff(x, axis=1)
    first, second, third, fourth = v.T
    day = third + fourth
    early = third - first
    late = fourth - second
    trend = early + late
    # The disagreement estimates sensitivity to the sampling clock; both contrasts contain shared count measurements.
    noise = np.abs(early - late)
    same = np.sign(early) == np.sign(late)
    consensus = np.where(
        same, 2 * np.sign(trend) * np.minimum(np.abs(early), np.abs(late)), 0
    )
    site = g[["site", "plate", "line"]].astype(str).agg("|".join, axis=1)
    cohort = (
        g[["site", "line", "drug", "dose", "state"]].astype(str).agg("|".join, axis=1)
    )
    local = np.zeros(len(g))
    sigma = np.zeros(len(g))
    peer = np.zeros(len(g))
    npeer = np.zeros(len(g))
    for label in np.unique(site):
        m = np.flatnonzero(site.to_numpy() == label)
        local[m] = np.median(trend[m])
        sigma[m] = np.median(noise[m])
    for label in np.unique(cohort):
        m = np.flatnonzero(cohort.to_numpy() == label)
        peer[m] = np.median(trend[m])
        npeer[m] = len(m)
    agreement = np.abs(trend) / (np.abs(trend) + noise + sigma + 1e-8)
    shared = (npeer * peer + 3 * local) / (npeer + 3)
    bounded = np.clip(trend, -(np.abs(day) + sigma), np.abs(day) + sigma)
    results = {"last_day": day}
    for key, correction in (
        ("individual", trend),
        ("consensus", consensus),
        ("group", local),
        ("matched", shared),
        ("reliability", agreement * bounded),
        ("hierarchical", agreement * bounded + (1 - agreement) * shared),
        ("concordant_group", np.where(trend * local > 0, consensus, 0)),
        ("halfday", 2 * (fourth - third)),
    ):
        for weight in (0.25, 0.5, 1.0):
            results[f"{key}/{weight}"] = day + weight * correction
    return results


def developmental(frame):
    dev = frame[frame.is_history].fillna({"state": ""}).reset_index(drop=True)
    by_institution = {}
    for site, s in dev.groupby("site", sort=True):
        s = s.reset_index(drop=True)
        logs = np.log2(s[CLOCKS].to_numpy() + 1)
        bank = posterior_curvature(s, logs)
        groups = s[s.dose.gt(0)]
        truth = np.log2((s.count72 + 1) / (s.count48 + 1))
        names = list(bank)
        losses = pd.DataFrame({k: abs(v - truth) for k, v in bank.items()}).loc[
            groups.index
        ]
        plate = (
            losses.assign(plate=groups.plate, drug=groups.drug)
            .groupby(["plate", "drug"])
            .mean()
            .groupby("plate")
            .mean()
            .mean()
        )
        by_institution.setdefault(s.institution.iloc[0], []).append(plate.to_numpy())
    inst = sorted(by_institution)
    points = np.array([np.mean(by_institution[k], axis=0) for k in inst])
    ratios = points / points[:, 0:1]
    result = {}
    for index, key in enumerate(inst):
        others = np.delete(ratios, index, axis=0)

        def pick(consider):
            return min(
                consider, key=lambda j: (others[:, j].max(), others[:, j].mean(), j)
            )

        result[key] = {}
        for name, ids in (
            ("allow_continuation", range(len(names))),
            ("forced_correction", range(1, len(names))),
        ):
            j = pick(ids)
            result[key][name] = {
                "choice": names[j],
                "mae": float(points[index, j]),
                "ratio_to_recent": float(ratios[index, j]),
                "worst_training_ratio": float(others[:, j].max()),
            }
    return {
        "historical_institutions": inst,
        "nested_held": result,
        "names": names,
        "institution_mae": {
            k: dict(zip(names, v.tolist())) for k, v in zip(inst, points)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("historical", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    dev = pd.read_csv(args.historical, float_precision="round_trip")
    info = developmental(dev)
    args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(json.dumps(info["nested_held"]))
