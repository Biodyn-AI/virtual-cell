"""Forecast the number of visible nuclei from three first-day counts."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from fucci_division_forecast import fingerprint


def count_forecast(n24, last_increment, attenuation, hours):
    steps = (np.asarray(hours, dtype=float) - 24.) / 12.
    if not np.isfinite(steps).all() or (steps < 0).any() or (steps > 2).any():
        raise ValueError("Forecast hours must be between 24 and 48")
    if attenuation < .2 or attenuation > 1. or not np.isfinite(attenuation):
        raise ValueError("The attenuation must lie between 0.2 and 1")
    # For a Gompertz population curve log increments form a geometric series.
    progress = steps if attenuation == 1. else attenuation*np.expm1(steps*np.log(attenuation))/(attenuation-1.)
    return n24 * np.exp2(last_increment * progress)


def external_forecasts(prefix, hours, attenuation):
    measured = np.asarray(prefix, dtype=float)
    if measured.shape != (3,) or not np.isfinite(measured).all() or np.min(measured) <= 0:
        raise ValueError("Enter positive finite counts at 0, 12 and 24 hours")
    first, second = np.diff(np.log2(measured))
    endogenous = np.clip(second/first, .2, 1.) if first > 0 else 1.
    # 0.25 is the squared 0.5 log2 reference change registered before validation.
    shrink = np.clip((first*second + .25*attenuation) / (first*first + .25), .2, 1.)
    return {k: count_forecast(measured[-1], second, q, hours) for k, q in
            (("regularized", shrink), ("own", endogenous), ("external", attenuation), ("half", .5), ("no_damping", 1.))}


def first_day(field):
    times = np.array(field["hours"])
    counts = np.array(field["counts"])
    indices = []
    for t in (0, 12, 24):
        match = np.flatnonzero(np.isclose(times, t, rtol=0., atol=1.e-5))
        if len(match) != 1:
            raise ValueError(f"Missing or duplicated {t} h count")
        indices.append(int(match[0]))
    return counts[indices]


def empirical_forecasts(prefix, donor_counts, donor_log_ratios):
    def features(counts):
        z = np.log2(counts)
        return np.column_stack([np.diff(z, axis=1), z[:, 0]])

    if not np.isfinite(donor_counts).all() or np.min(donor_counts) <= 0 or not np.isfinite(donor_log_ratios).all():
        raise ValueError("Donor trajectories require complete positive counts and finite ratios")
    x, z = features(donor_counts), features(np.array(prefix)[None, :])[0]
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1.e-8] = 1.
    x, z = (x-center)/scale, (z-center)/scale
    distances = ((x[:, :2] - z[:2])**2).sum(axis=1)
    neighbors = np.argsort(distances, kind="stable")[:3]
    ybar = donor_log_ratios.mean(axis=0)
    coef = np.linalg.solve(x.T@x + 2.*np.eye(x.shape[1]), x.T@(donor_log_ratios-ybar))
    return {"median_ratio": prefix[-1]*np.exp2(np.median(donor_log_ratios, axis=0)),
            "three_nearest": prefix[-1]*np.exp2(donor_log_ratios[neighbors].mean(axis=0)),
            "ridge": prefix[-1]*np.exp2(ybar + z @ coef)}


def external_fit(measurement):
    original = load(measurement)
    pairs = []
    for panel in original["movies"].values():
        intervals = np.array([row[1:3] for row in panel["table"]])
        totals = np.array([((intervals[:, 0]<=t) & (t<=intervals[:, 1])).sum() for t in (0,24,48,72)])
        if min(totals) < 1:
            raise ValueError("Empty source field")
        diffs = np.diff(np.log2(totals))
        pairs.extend(zip(diffs[:-1], diffs[1:]))
    x, y = np.array(pairs).T
    return float(np.clip(x@y/(x@x), .2, 1.))


def freeze(prefix_path, measurement):
    prefix = load(prefix_path)
    attenuation = external_fit(measurement)
    hours = prefix["target_hours"]
    outputs, excluded = {}, {}
    for name, field in prefix["fields"].items():
        try:
            counts = first_day(field)
            outputs[name] = {"predictions": {"gompertz_"+k: v.tolist() for k, v in external_forecasts(counts, hours, attenuation).items()}}
        except ValueError as exc:
            excluded[name] = str(exc)
    if not outputs:
        raise ValueError("No first-day field has a complete positive baseline")
    return {"source_sha256": fingerprint(measurement), "prefix_sha256": fingerprint(prefix_path),
            "code_sha256": fingerprint(Path(__file__)), "attenuation": attenuation, "hours": hours,
            "primary": "gompertz_regularized", "fields": outputs, "excluded_prefixes": excluded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    fit = actions.add_parser("freeze")
    for path in ("prefix", "measurement", "output"):
        fit.add_argument(path, type=Path)
    pred = actions.add_parser("predict")
    pred.add_argument("calibration", type=Path)
    pred.add_argument("--counts", type=float, nargs=3, required=True, metavar=("H0", "H12", "H24"))
    pred.add_argument("--hours", type=float, nargs="+", required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        save(args.output, freeze(args.prefix, args.measurement))
        print(fingerprint(args.output))
    else:
        try:
            print(json.dumps({k: v.tolist() for k,v in external_forecasts(args.counts, args.hours, load(args.calibration)["attenuation"]).items()}, indent=2))
        except ValueError as exc:
            parser.error(str(exc))
