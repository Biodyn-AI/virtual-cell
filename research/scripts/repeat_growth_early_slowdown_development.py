"""Measure density and time-dependent growth forecasts using already released late counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_growth_early_slowdown import bank

GROUP = ["site", "plate", "line", "drug", "dose"]
TIMES = (0, 12, 24, 36, 48)


def collect(w, source, legacy):
    keys = GROUP + ["acquisition", "well"]
    physical = pd.read_csv(
        source / "late_nuclear_counts.csv",
        float_precision="round_trip",
        dtype={"plate": str, "well": str, "acquisition": str},
    )
    observed = physical[keys + ["count48", "count72"]]
    inputs = pd.concat(
        [
            pd.read_csv(
                w / (s + "_early.csv.gz"),
                dtype={"plate": str, "well": str, "acquisition": str},
                float_precision="round_trip",
            )
            for s in ("read_penn", "read_original", "read_validation")
        ]
    )
    merged = inputs.merge(
        observed, on=keys, validate="one_to_one", suffixes=("", "_released")
    )
    if len(merged) != len(physical) or not np.array_equal(
        merged.count48, merged.count48_released
    ):
        raise ValueError("Earlier source counts or roster changed")
    files = [merged]
    for n in ("prefix_48.npz", "development/history_48.npz"):
        with np.load(legacy / n) as z:
            fields = {k: z[k] for k in GROUP + ["well"]}
            site = z["site"]
            keep = np.array(
                [
                    v
                    in {
                        "Harvard",
                        "Düsseldorf",
                        "Boston dose objects",
                        "Boston repeat objects",
                    }
                    for v in site
                ]
            )
            # The other historical HTS acquisition shares Vanderbilt infrastructure with the prospective heart-cell work.
            f = pd.DataFrame({k: v[keep] for k, v in fields.items()})
            if n.startswith("development"):
                y = z["actual"][keep]
            else:
                with np.load(legacy / "truth_48.npz") as tr:
                    if any(not np.array_equal(tr[k], z[k]) for k in fields):
                        raise ValueError("Changed original forecast roster")
                    y = tr["actual"][keep]
            log_values = z["prefix"][keep][:, ::2]
            for j, t in enumerate(TIMES):
                f[f"count{t}"] = np.maximum(0, np.exp2(log_values[:, j]) - 1)
            f["count72"] = np.maximum(0, np.exp2(log_values[:, -1] + y) - 1)
            f["acquisition"] = f.plate
            f["background"] = "original"
            f["cohort"] = f.site
            files.append(f)
    return pd.concat(files, ignore_index=True)


def evaluate(w, source, legacy):
    f = collect(w, source, legacy)
    keys = GROUP + ["background", "acquisition"]
    g = f.groupby(keys, as_index=False)[[f"count{t}" for t in (*TIMES, 72)]].mean()
    z = np.log2(g[[f"count{t}" for t in TIMES]].to_numpy() + 1)
    units = (
        g[["site", "acquisition", "line", "background"]]
        .astype(str)
        .agg("|".join, axis=1)
        .to_numpy()
    )
    forecasts, panel = bank(z, units, g.drug.to_numpy(), g.dose.to_numpy())
    for name, v in forecasts.items():
        g[name] = (g.count48 + 1) * np.exp2(v)
    # First average the issued count within the original physical report, then evaluate its log change.
    out = g.groupby(GROUP, as_index=False)[["count48", "count72", *forecasts]].mean()
    for name in forecasts:
        out[name] = np.log2(out[name] / (out.count48 + 1))
    out["observed"] = np.log2((out.count72 + 1) / (out.count48 + 1))
    out = out[out.dose.gt(0) & out.observed.notna()]
    studies = dict(tuple(out.groupby("site")))
    n = studies["Nyman"]
    studies["Nyman original"] = n[n.plate.eq("A2058-original")]
    studies["Nyman validation"] = n[n.plate.ne("A2058-original")]
    report = {}
    for site, s in studies.items():
        err = abs(s[list(forecasts)].subtract(s.observed, axis=0))
        err["plate"] = s.plate
        err["drug"] = s.drug
        scored = err.groupby(["plate", "drug"]).mean().groupby(level=0).mean().mean()
        report[site] = {"groups": len(s), "methods": scored.to_dict()}
    return report, panel, out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("legacy", type=Path)
    a = p.parse_args()
    report, choices, rows = evaluate(a.work, a.source, a.legacy)
    with (a.work / "development_scores.json").open("x") as s:
        json.dump(
            {"panels": report, "early_choices": choices}, s, indent=2, allow_nan=False
        )
    rows.to_csv(a.work / "development_predictions.csv.gz", index=False)
