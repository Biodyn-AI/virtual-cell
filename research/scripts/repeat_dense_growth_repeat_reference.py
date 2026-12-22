"""Measure longitudinal reconstruction, decline detection and physical repeat reference after F23 release."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def growth(early, late):
    return math.log2((late + 1) / (early + 1))


def call_table(actual, predicted, initial, fall):
    gold = [y <= (1 - fall) * x for x, y in zip(initial, actual, strict=True)]
    call = [y <= (1 - fall) * x for x, y in zip(initial, predicted, strict=True)]
    joint = sum(g and c for g, c in zip(gold, call, strict=True))
    return {
        "groups": len(gold),
        "observed": sum(gold),
        "called": sum(call),
        "true_positives": joint,
        "false_positives": sum(call) - joint,
        "missed": sum(gold) - joint,
    }


def evaluate(source, fit):
    released = json.loads((source / "f23_physical_release.json").read_text())
    late_path = source / "late_nuclear_counts.csv"
    seal_path = fit / "f23_joint_numeric_seal.json"
    seal = json.loads(seal_path.read_text())
    if (
        digest(late_path) != released["late_physical_sha256"]
        or digest(seal_path) != released["joint_forecast_sha256"]
    ):
        raise ValueError("Released comparison is not bound")
    points = fit / seal["forecast"]
    if digest(points) != seal["files"][seal["forecast"]]:
        raise ValueError("Forecast field changed")
    with np.load(points, allow_pickle=False) as bank:
        chosen = bank["names"].tolist().index(seal["nominee"])
        forecasts = dict(
            zip(bank["group_id"].tolist(), bank["values"][chosen].tolist(), strict=True)
        )
        native = dict(
            zip(bank["group_id"].tolist(), bank["counts"][chosen].tolist(), strict=True)
        )
    early = read(source / "early_physical.csv")
    late = {(r["group_id"], r["well"]): r for r in read(late_path)}
    members = defaultdict(list)
    summary = defaultdict(list)
    technical = defaultdict(list)
    for e in early:
        if e["eligible"] != "1":
            continue
        obs = late[e["group_id"], e["well"]]
        if obs["count72"] == "":
            continue
        members[e["group_id"]].append((float(e["count48"]), float(obs["count72"])))
    for group in read(source / "target_groups.csv"):
        key = group["group_id"]
        physical = members[key]
        if len(physical) != int(group["physical_members"]):
            continue
        count48 = mean(x for x, _ in physical)
        count72 = mean(y for _, y in physical)
        actual = growth(count48, count72)
        pred = forecasts[key]
        if not math.isclose(count48, float(group["count48"]), abs_tol=1e-8):
            raise ValueError("Physical denominator changed")
        predicted_count = native[key]
        reconstructed = max(0, (count48 + 1) * 2**pred - 1)
        if not math.isclose(predicted_count, reconstructed, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Forecast count and change mismatch")
        if group["role"] == "primary" or (
            group["site"] == "CoteAzur-DDR" and group["role"] == "sensitivity"
        ):
            summary[group["site"]].append(
                (group, count48, count72, actual, pred, predicted_count)
            )
            if len(physical) > 1:
                for ix, (x, y) in enumerate(physical):
                    peers = physical[:ix] + physical[ix + 1 :]
                    effect = growth(
                        mean(xx for xx, _ in peers), mean(yy for _, yy in peers)
                    )
                    technical[group["site"]].append(
                        (abs(effect - growth(x, y)), abs(pred - growth(x, y)))
                    )
    sites = {}
    for site, items in summary.items():
        physical_groups = defaultdict(list)
        for g, _, _, actual, pred, _ in items:
            key = g["drug"], g["dose"], g["state"], g["background"]
            physical_groups[key].append((g["acquisition"], actual, pred))
        peer_errors = []
        for sequence in physical_groups.values():
            for acq, actual, pred in sequence:
                others = [effect for peer, effect, _ in sequence if peer != acq]
                if others:
                    peer_errors.append(
                        [abs(median(others) - actual), abs(pred - actual)]
                    )

        def paired(scores):
            return (
                {
                    "comparisons": len(scores),
                    "peer_mae": mean(x for x, _ in scores),
                    "model_mae": mean(y for _, y in scores),
                }
                if scores
                else {"comparisons": 0}
            )

        initial = [x for _, x, _, _, _, _ in items]
        actual = [y for _, _, y, _, _, _ in items]
        pred = [v for _, _, _, _, _, v in items]
        sites[site] = {
            "evaluated_positive_groups": len(items),
            "biological_peer": paired(peer_errors),
            "within_group_peer": paired(technical[site]),
            "fall_25pct": call_table(actual, pred, initial, 0.25),
            "fall_50pct": call_table(actual, pred, initial, 0.5),
        }
    # Keep the frozen growth forecasts when removing source-annotated field
    # observations. The physical denominator is recomputed on the same columns
    # at both clocks so that removing a field does not change just one endpoint.
    cote = defaultdict(list)
    for r in early:
        if r["site"] != "CoteAzur-DDR" or r["role"] != "sensitivity":
            continue
        obs = late[r["group_id"], r["well"]]
        flagged = (
            any(r.get("star" + str(h)) == "True" for h in (0, 12, 24, 36, 48))
            or obs["star72"] == "True"
        )
        if obs["count72"] and r["count48"]:
            cote[r["group_id"]].append(
                (float(r["count48"]), float(obs["count72"]), flagged)
            )
    flag_report = {}
    for key, readings in cote.items():
        subset = [(a, b) for a, b, flag in readings if not flag]
        if len(subset) != len(readings) and subset:
            ref = growth(mean(x for x, _ in subset), mean(y for _, y in subset))
            full = growth(mean(v[0] for v in readings), mean(v[1] for v in readings))
            flag_report[key] = {
                "source_columns": len(readings),
                "retained": len(subset),
                "original_change": full,
                "unstarred_paired_change": ref,
                "frozen_predicted_change": forecasts[key],
            }
    sites["CoteAzur-DDR"]["asterisk_sensitivity_changed_groups"] = flag_report
    return {
        "family": 23,
        "nominee": seal["nominee"],
        "joint_forecast_sha256": released["joint_forecast_sha256"],
        "late_physical_sha256": released["late_physical_sha256"],
        "physical_comparisons": "Equal weight per eligible positive source condition for biological peer and per physical member for within-group peer. Other runs supply a reference based on their observed 48-to-72-hour change. Native absolute count and threshold comparisons use each group's own source means.",
        "sites": sites,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("fit", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.source, a.fit), indent=2, sort_keys=True))
