"""Audit the frozen count arithmetic and the effect of two-drug calibration for all methods."""

import argparse
from pathlib import Path

import numpy as np

from count_extension import TEST_DRUGS, read_counts
from lineage_clock import load, save
from population_arrest_transfer import digest


def audit(raw, frozen, scored):
    f, s = load(frozen), load(scored)
    if digest(frozen) != s["frozen_sha256"]:
        raise ValueError("Forecast identity differs")
    d = read_counts(next(raw.glob("Screen20312_*.xlsx")), TEST_DRUGS, np.inf)
    differences = {}
    checks = 0
    for file, panel in f["panels"].items():
        t = read_counts(raw / file, TEST_DRUGS, 24.0)
        target = read_counts(raw / file, TEST_DRUGS, np.inf)
        actual = {(r["drug"], r["dose"]): r["truth"] for r in s["panels"][file]["observed"]}
        for row in panel["forecasts"]:
            drug, dose = row["drug"], row["dose"]
            hours, prefix = t[drug][dose]
            dt, dy = d[drug][dose]
            expected = prefix[-1] + np.interp(48, dt, dy) - np.interp(hours[-1], dt, dy)
            if abs(expected - row["pred"]["donor_change"]) > 1e-10:
                raise ValueError("Donor change differs from original registered arithmetic")
            if abs(np.interp(48, *target[drug][dose]) - actual[drug, dose]) > 1e-10:
                raise ValueError("Receiving endpoint differs")
            checks += 1
        tiers = s["panels"][file]["tiers"]
        for model, errors in tiers["pred"]["drug_mae"].items():
            calibrated = tiers["calibrated"]["drug_mae"][model]
            differences.setdefault(model, []).append([errors[drug] - calibrated[drug] for drug in TEST_DRUGS])
    samples = np.indices((len(TEST_DRUGS),) * len(TEST_DRUGS)).reshape(len(TEST_DRUGS), -1)
    changes = {}
    for model, matrix in differences.items():
        gains = np.mean(matrix, axis=0)
        changes[model] = {
            "mae_gain": float(gains.mean()),
            "paired_drug_ci95": np.quantile(gains[samples].mean(axis=0), [0.025, 0.975]).tolist(),
            "per_drug_gain": dict(zip(TEST_DRUGS, gains.tolist())),
        }
    return {
        "score_sha256": digest(scored),
        "endpoint_and_donor_change_checks": checks,
        "offset_effects": changes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(
        args.output,
        audit(
            args.raw,
            args.results / "count_extension_frozen.json.gz",
            args.results / "count_extension_scores.json.gz",
        ),
    )
    print(digest(args.output))
