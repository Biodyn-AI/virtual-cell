"""Measure reference disagreement from separate plates or numbered biological experiments."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from repeat_sparse_count_sources import digest, group_key, verify_forecast_field


def change(wells):
    counts = np.array([[float(w["count48"]), float(w["count72"])] for w in wells])
    start, end = counts.mean(axis=0)
    return float(np.log2((end + 1) / (start + 1)))


def physical_pairs(rows):
    by_condition = defaultdict(list)
    for row in rows:
        key = group_key(row)
        if key[-1] > 0:
            # Oregon plate is the repeat axis. Kraków plate denotes a distinct thermal/drug background.
            condition = key if key[0] == "Kraków" else (key[0], "", *key[2:])
            by_condition[condition].append(row)
    for condition, wells in sorted(by_condition.items()):
        site = condition[0]
        if len({w["acquisition"] for w in wells}) != len(wells):
            raise ValueError(f"Duplicated physical acquisition for {condition}")
        if site == "Kraków" and len(wells) != 4:
            raise ValueError(
                "Four enrolled Kraków experiments are required per original group"
            )
        if site == "Oregon":
            wells = [w for w in wells if w["count72"] != ""]
        for n in (1, 2) if site == "Kraków" else (1,):
            for held in combinations(wells, n):
                donors = [w for w in wells if w not in held]
                if not donors or any(w["count72"] == "" for w in (*held, *donors)):
                    continue
                donor_values = [change([w]) for w in donors]
                ref = (
                    change(donors) if site == "Kraków" else float(np.mean(donor_values))
                )
                truth = change(held)
                yield {
                    "key": group_key(held[0]),
                    "mode": {
                        ("Kraków", 1): "one_run",
                        ("Kraków", 2): "two_runs",
                        ("Oregon", 1): "other_plates",
                    }[site, n],
                    "held": "|".join(w["acquisition"] for w in held),
                    "donors": "|".join(w["acquisition"] for w in donors),
                    "truth": truth,
                    "reference": ref,
                    "single_repeat_mae": float(
                        np.mean(np.abs(np.array(donor_values) - truth))
                    ),
                }


def summarize(stage, run, cases_path):
    with (stage / "early_nuclear_counts.csv").open() as stream:
        seal = verify_forecast_field(stage, run, list(csv.DictReader(stream)))
    release = json.loads((stage / "f20_physical_release.json").read_text())
    physical_path = stage / "late_nuclear_counts.csv"
    if release["late"] != digest(physical_path) or release[
        "joint_forecast_sha256"
    ] != digest(run / "f20_joint_numeric_seal.json"):
        raise ValueError("Physical measurement release has changed")
    with physical_path.open() as stream:
        cases = list(physical_pairs(list(csv.DictReader(stream))))
    all_file = "all_methods.npz"
    if all_file not in seal["files"]:
        raise ValueError("Missing complete and partial forecast file in receipt")
    with np.load(run / all_file, allow_pickle=False) as bank:
        ids = list(
            zip(
                *(bank[k].tolist() for k in ("site", "plate", "line", "drug", "dose")),
                strict=True,
            )
        )
        preds = dict(zip(ids, bank["values"].T, strict=True))
        names = bank["names"].tolist() + [
            "repeat_consensus",
            "single_other_repeat_expected_error",
        ]
    with gzip.open(cases_path, "wt") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "site",
                "plate",
                "line",
                "drug",
                "dose",
                "mode",
                "held",
                "donors",
                "truth",
                "reference",
                "single_repeat_mae",
            ),
        )
        writer.writeheader()
        for case in cases:
            key = case["key"]
            writer.writerow(
                {
                    **dict(
                        zip(("site", "plate", "line", "drug", "dose"), key, strict=True)
                    ),
                    **{k: v for k, v in case.items() if k != "key"},
                }
            )
    summary = {}
    for mode in ("other_plates", "one_run", "two_runs"):
        trials = [c for c in cases if c["mode"] == mode]
        per_group = defaultdict(list)
        for c in trials:
            per_group[c["key"]].append(
                np.r_[
                    np.abs(preds[c["key"]] - c["truth"]),
                    abs(c["reference"] - c["truth"]),
                    c["single_repeat_mae"],
                ]
            )
        means = {k: np.mean(v, axis=0) for k, v in per_group.items()}
        scores, support = {}, {}
        # A partial method and its measurement reference must use precisely the same groups.
        for j, name in enumerate(names):
            by_curve = defaultdict(list)
            for key, err in means.items():
                if np.isfinite(err[j]):
                    by_curve[key[:-1]].append([err[j], err[-2]])
            by_plate = defaultdict(list)
            for curve, err in by_curve.items():
                by_plate[curve[:2]].append(np.mean(err, axis=0))
            estimate = (
                np.mean([np.mean(e, axis=0) for e in by_plate.values()], axis=0)
                if by_plate
                else (None, None)
            )
            scores[name] = estimate[0]
            support[name] = {
                "physical_dose_groups": sum(len(e) for e in by_curve.values()),
                "reference_mae_on_same_groups": estimate[1],
            }
        summary[mode] = {
            "cases": len(trials),
            "physical_dose_groups": len(per_group),
            "plate_or_backgrounds": len({k[:2] for k in means}),
            "different_held_sets": len({c["held"] for c in trials}),
            "mae": scores,
            "method_support": support,
        }
    return {
        "nominee": seal["nominee"],
        "forecast_sha256": seal["files"][all_file],
        "summary": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.stage, args.run, args.cases), indent=2, ensure_ascii=False
        )
    )
