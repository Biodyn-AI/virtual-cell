"""Two-hour human-cell division forecasts conditional on measured phase and time since phase entry."""

import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import STAGES, load
from lineage_clock_h9 import cases, direct
from lineage_clock_phase import probability


def phase_forecast(root, stage, elapsed, calibration):
    if stage not in STAGES or not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Use G1, S or G2 and a finite nonnegative phase age in hours")
    if calibration not in ("complete_cycles", "tracked_population"):
        raise ValueError("Unknown donor population")
    path = root / (
        "lineage_clock_h9_donor.json.gz"
        if calibration == "complete_cycles"
        else "lineage_clock_phase_donor.json.gz"
    )
    fit = load(path)
    if calibration == "complete_cycles":
        landmarks = cases(fit["donor_cycles"])
        sample = np.array([[r["stage_h"], r["y"]] for r in landmarks if r["stage"] == stage])
    else:
        sample = np.array([[r[1], r[4]] for r in fit["donor_landmarks"] if r[0] == stage])
    max_hours = max(fit["laws"]["km"][stage]["time"]) / 12
    if elapsed >= max_hours - 0.5 / 12:
        raise ValueError(f"Phase age falls outside donor support (less than {max_hours:g} h)")
    rounded = int(np.floor(elapsed * 12 + 0.5))
    distance = abs(sample[:, 0] - elapsed)
    keep = distance <= np.sort(distance)[min(29, len(distance) - 1)]
    out = {
        "calibration": calibration,
        "current_phase": stage,
        "effective_phase_age_hours": rounded / 12,
        "forecast_horizon_hours": 2.0,
        "max_observed_stage_hours": max_hours,
        "nearest_stage_probability": float((sample[keep, 1].sum() + 0.5) / (keep.sum() + 1)),
        "empirical_stage_probability": probability(stage, rounded, fit["laws"]["km"]),
        "gamma_stage_probability": probability(stage, rounded, fit["laws"]["gamma"]),
        "exponential_stage_probability": probability(stage, rounded, fit["laws"]["exponential"]),
    }
    if calibration == "complete_cycles":
        donor = np.array([c["durations"] for c in fit["donor_cycles"]])
        out["direct_donor_probability"] = direct(donor, stage, elapsed, 2.0)
        out["phase_only_probability"] = fit["phase_rate"][stage]
    else:
        out["phase_only_probability"] = fit["previous_fit"]["phase_rate"][stage]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--hours-in-phase", type=float, required=True)
    p.add_argument("--calibration", choices=("complete_cycles", "tracked_population"), required=True)
    args = p.parse_args()
    print(
        json.dumps(
            phase_forecast(
                Path(__file__).resolve().parents[1] / "results",
                args.stage,
                args.hours_in_phase,
                args.calibration,
            ),
            indent=2,
            allow_nan=False,
        )
    )
