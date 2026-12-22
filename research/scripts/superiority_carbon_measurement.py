"""Measure the value of one later isotope observation on known, fixed experimental outcomes."""

import argparse
import json
from pathlib import Path
import numpy as np
from superiority_carbon_slowdown import relaxation
from superiority_carbon_kinetics import extrapolators


def at_cutoff(times, values, cutoff, future):
    times = np.asarray(times)
    values = np.asarray(values)
    mask = times <= cutoff
    if future <= cutoff or cutoff not in times:
        raise ValueError("The forecast needs an observed issue time and a later target")
    prior_t, prior_y = times[mask], values[mask]
    bank = extrapolators(prior_t, prior_y, future)
    bank["relaxation"] = relaxation(prior_t, prior_y, future)
    return bank


def records(folder):
    early = json.loads((folder / "series_inputs.json").read_text())["0"]
    late = json.loads((folder / "series_evaluation.json").read_text())
    for key, panel in early.items():
        if key.startswith("CODE"):
            continue
        t = list(panel["hours"])
        y = list(panel["values"])
        for row in late:
            if row["id"] == key:
                t.append(float(row["horizon"]))
                y.append(row["observed"])
        if key.startswith("Lee/"):
            cutoffs = [(1, 3, 12), (3, 12, 24)]
        elif key.startswith("DirectInfusion/HEK"):
            cutoffs = [(3, 6, 24)]
        else:
            cutoffs = [(1, 3, 6)]
        for t0, t1, target in cutoffs:
            yield key, t, y, t0, t1, target
    pulse = json.loads((folder / "pulse_inputs.json").read_text())["0"]
    ends = json.loads((folder / "pulse_scores.json").read_text())["0"]
    for cell, y in pulse.items():
        # The authors show the zero-time bars as entirely unlabeled.
        yield f"Bayram/{cell}/glutamine", [0, 15, 30, 60, 180], [
            [1, 0, 0, 0],
            *y,
            ends[cell]["observed"],
        ], 30, 60, 180


def review(folder):
    measurements = {}
    for key, t, y, t0, t1, target in records(folder):
        if not (t0 in t and t1 in t and target in t):
            continue
        truth = np.asarray(y[t.index(target)])
        name = "/".join(key.split("/")[:2]) + "/" + str(target)
        panel = measurements.setdefault(name, {"cutoffs": [t0, t1], "profiles": {}})
        cells = {}
        for cutoff in (t0, t1):
            estimates = at_cutoff(t, y, cutoff, target)
            cells[str(cutoff)] = {
                n: float(0.5 * np.abs(v - truth).sum()) for n, v in estimates.items()
            }
        panel["profiles"][key] = cells
    for panel in measurements.values():
        rows = list(panel["profiles"].values())
        panel["means"] = {
            str(t): {
                n: float(np.mean([r[str(t)][n] for r in rows])) for n in rows[0][str(t)]
            }
            for t in panel["cutoffs"]
        }
    (folder / "measurement_scores.json").write_text(
        json.dumps(measurements, indent=2, allow_nan=False) + "\n"
    )
    for p, d in measurements.items():
        a, b = (d["means"][str(t)] for t in d["cutoffs"])
        print(
            p,
            len(d["profiles"]),
            *(round(q[k], 5) for k in ("two_stage", "persistence") for q in (a, b)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    review(args.folder)
