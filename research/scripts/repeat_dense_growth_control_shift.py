"""Measure how much of the cardiomyocyte count decline is shared with the same plate's vehicle."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from repeat_dense_growth_repeat_reference import call_table, digest, growth, read


def control_reference(wells):
    if not wells or any(min(x, y) < 0 for x, y in wells):
        raise ValueError("Nonnegative original matched control counts required")
    return growth(mean(y[0] for y in wells), mean(y[1] for y in wells))


def review(source, fit):
    exact_file = source / "late_nuclear_counts.csv"
    delayed_file = source / "screen3_delayed_acquisition.csv"
    release = json.loads((source / "f23_physical_release.json").read_text())
    report_path = source / "screen3_delayed_report.json"
    if not report_path.is_file():
        report_path = source / "remote_screen3_delayed_report.json"
    delayed = json.loads(report_path.read_text())
    seal_path = fit / "f23_joint_numeric_seal.json"
    if (
        digest(exact_file) != release["late_physical_sha256"]
        or digest(delayed_file) != delayed["delayed_sha256"]
        or digest(seal_path) != release["joint_forecast_sha256"]
    ):
        raise ValueError("Counts or release receipts changed")
    seal = json.loads(seal_path.read_text())
    bankpath = fit / seal["forecast"]
    if digest(bankpath) != seal["files"][seal["forecast"]]:
        raise ValueError("Nominee prediction bank changed")
    with np.load(bankpath) as bank:
        pred = dict(
            zip(
                bank["group_id"].tolist(),
                bank["values"][bank["names"].tolist().index(seal["nominee"])],
                strict=True,
            )
        )
    late = {
        (r["group_id"], r["well"]): float(r["count72"])
        for r in read(exact_file)
        if r["count72"]
    }
    late.update(
        {
            (r["group_id"], r["well"]): float(r["count_delayed"])
            for r in read(delayed_file)
        }
    )
    controls = defaultdict(list)
    treated = defaultdict(list)
    for r in read(source / "early_physical.csv"):
        if (
            r["site"] != "Vanderbilt-Burnette"
            or r["acquisition"] not in ("screen3", "screen4")
            or r["eligible"] != "1"
        ):
            continue
        endpoint = late[r["group_id"], r["well"]]
        values = (float(r["count48"]), endpoint)
        if r["arm"] == "control":
            controls[r["plate"]].append((r["group_id"], values))
        else:
            treated[r["plate"]].append((r, values))
    panels = {}
    for plate, wells in treated.items():
        vehicles = controls[plate]
        if len({k for k, _ in vehicles}) != 1:
            raise ValueError("Unmatched vehicle groups")
        shift = control_reference([values for _, values in vehicles])
        issued_vehicle = float(pred[vehicles[0][0]])
        y = np.array([growth(*counts) for _, counts in wells])
        numerator = np.array([counts[0] for _, counts in wells])
        observed = np.array([counts[1] for _, counts in wells])
        predicted = np.array([pred[r["group_id"]] for r, _ in wells])
        # These corrections deliberately use a held vehicle measurement. They are
        # retrospective decomposition, never scored as a deployable forecast.
        oracle = predicted + shift - issued_vehicle
        oracle_counts = np.maximum(0, (numerator + 1) * np.exp2(oracle) - 1)
        panels[plate] = {
            "clock_hours": float(72 if plate.startswith("screen4") else 72 + 32 / 60),
            "controls": len(vehicles),
            "treated": len(wells),
            "vehicle_observed_change": shift,
            "vehicle_issued_change": issued_vehicle,
            "vehicle_48_mean": mean(v[0] for _, v in vehicles),
            "vehicle_later_mean": mean(v[1] for _, v in vehicles),
            "median_treated_change": float(np.median(y)),
            "treated_below_vehicle": int((y < shift).sum()),
            "quarter_count_falls": int((observed <= 0.75 * numerator).sum()),
            "quarter_count_falls_below_vehicle": int(
                ((observed <= 0.75 * numerator) & (y < shift)).sum()
            ),
            "raw_nominee_mae": float(np.mean(abs(predicted - y))),
            "held_vehicle_shifted_nominee_mae": float(np.mean(abs(oracle - y))),
            "held_vehicle_only_mae": float(np.mean(abs(shift - y))),
            "held_vehicle_shifted_quarter_calls": call_table(
                observed.tolist(), oracle_counts.tolist(), numerator.tolist(), 0.25
            ),
            "held_vehicle_shifted_half_calls": call_table(
                observed.tolist(), oracle_counts.tolist(), numerator.tolist(), 0.5
            ),
        }
    return {
        "status": "Post-release decomposition using the observed late vehicle, unavailable during forecasting.",
        "nominee": seal["nominee"],
        "joint_forecast_sha256": digest(seal_path),
        "delayed_physical_sha256": digest(delayed_file),
        "exact_physical_sha256": digest(exact_file),
        "plates": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("fit", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.source, args.fit), indent=2, sort_keys=True))
