"""Verify the frozen two-site issue before scoring original 90-minute ERK intensities."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from repeat_erk_akt_original_45 import design, linked_outcomes, sources
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def summarize(fields, truth, forecast, names, linked_at_start):
    who = names.index("two_reporter_relaxation")
    rivals = np.arange(len(names)) != who
    unique = np.unique(fields)
    reports = {}
    observations = np.isfinite(truth)
    for site in sorted({f.split("/")[0] for f in unique}):
        days = {}
        blocks = {}
        field_report = {}
        sampling = None
        covered = outside = 0
        for field in [value for value in unique if value.startswith(site+"/")]:
            focus = fields == field
            ok = focus & observations
            if not ok.any():
                raise ValueError(f"No observable ERK endpoints in original field {field}")
            errors = np.abs(forecast[ok] - truth[ok, None])
            date = field.split("/")[1]
            days.setdefault(date, []).append(errors.mean(axis=0))
            lost_start = ~linked_at_start[ok]
            if lost_start.any():
                blocks.setdefault(date, []).append(errors[lost_start].mean(axis=0))
            outside += int(lost_start.sum())
            covered += int(ok.sum())
            field_report[field] = {
                "enrolled": int(focus.sum()), "observable": int(ok.sum()),
                "mae": dict(zip(names, errors.mean(axis=0).tolist(), strict=True)),
            }
            if site == "Amsterdam":
                sampling = errors
        means = {date: np.mean(values, axis=0) for date, values in days.items()}
        physical = np.asarray(list(means.values()))
        aggregate = physical.mean(axis=0)
        if site == "Amsterdam":
            if len(field_report) != 1:
                raise ValueError("The frozen Amsterdam study contains one held movie")
            unit = "cells conditional on the single acquisition"
        else:
            sampling = physical
            unit = "independent acquisition dates"
        rng = np.random.default_rng(630045)
        margins = []
        for _ in range(2000):
            scores = sampling[rng.integers(len(sampling), size=len(sampling))].mean(0)
            margins.append(float(scores[rivals].min()-scores[who]))
        best = np.flatnonzero(rivals)[np.argmin(aggregate[rivals])]
        reports[site] = {
            "enrolled": sum(r["enrolled"] for r in field_report.values()),
            "observable": covered, "acquisitions": len(days), "fields": len(field_report),
            "mae": dict(zip(names, aggregate.tolist(), strict=True)),
            "rank": 1 + int((aggregate < aggregate[who]-1e-12).sum()),
            "strongest": names[best], "strongest_gain": float(aggregate[best]-aggregate[who]),
            "paired_95": np.quantile(margins, [0.025,0.975]).tolist(), "unit": unit,
            "per_acquisition_mae": {date: dict(zip(names, values.tolist(), strict=True)) for date, values in means.items()},
            "per_field": field_report,
            "scored_without_unique_baseline_track": outside,
            "mae_without_unique_baseline_track": dict(zip(names, np.mean([np.mean(v, axis=0) for v in blocks.values()], axis=0).tolist(), strict=True)) if blocks else None,
        }
    return reports


def score(root):
    stage = root / "original45"
    issuance = json.loads((stage / "forecasts.json").read_text())
    with np.load(stage / "forecasts.npz", allow_pickle=False) as z:
        if (issuance["forecast"] != digest(stage / "forecasts.npz")
            or issuance["plan"] != digest(stage / "frozen_plan.md")
            or issuance["raw_inputs"] != digest(stage / "query_early.npz")):
            raise ValueError("Original joint forecast seal changed")
        forecast, names, ids = z["values"], z["names"].tolist(), z["ids"]
    with np.load(stage / "query_early.npz", allow_pickle=False) as z:
        fields, features = z["fields"], z["x"]
        if not np.array_equal(ids, z["ids"]) or set(f.split("/")[0] for f in fields) != {"Amsterdam", "Bern"}:
            raise ValueError("Both original receiving laboratories must have issued")
    held, start_link = {}, {}
    for field, frames in sources(root, {0, 45, 90}):
        keys, original_x = design(frames[0], frames[45])
        mask = fields == field
        row_ids = [field + "/" + key for key in keys]
        if not np.array_equal(row_ids, ids[mask]) or not np.array_equal(original_x, features[mask]):
            raise ValueError("An original issue-time physical field failed to reproduce")
        held.update(zip(row_ids, linked_outcomes(keys, frames[45], frames[90]), strict=True))
        first = [v[2] for v in frames[0].values()]
        unique = {key for key, count in Counter(first).items() if count == 1 and key.lower() not in ("nan","0","","-1")}
        start_link.update({name: frames[45][key][2] in unique for name, key in zip(row_ids, keys, strict=True)})
    if set(held) != set(ids):
        raise ValueError("Missing or unexpected physical keys")
    truth = np.array([held[k] for k in ids])
    linked = np.array([start_link[k] for k in ids])
    projection = stage / "held_physical_projection.npz"
    save_npz(projection, dict(ids=ids, observed_erk=truth, linked_at_baseline=linked))
    save_json(stage / "held_results.json", {
        "issue_sha256": digest(stage / "forecasts.json"), "physical_projection_sha256": digest(projection),
        "sites": summarize(fields, truth, forecast, names, linked),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    score(args.root)
