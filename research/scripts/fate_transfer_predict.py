"""Export a measured CDK2 transition clock and forecast low activity in a new cell."""
import argparse
import json
from pathlib import Path

import numpy as np

from fate_transfer_cdk2 import ARMS, digest, labels, read_donor, transition
from lineage_clock import load, save


def calibrate(source, prefix):
    donor = read_donor(source)
    external = transition(*labels(donor, 4), 4)
    measured = load(prefix)
    laws = {}
    for condition in ARMS:
        activity = np.array(measured[condition], dtype=float)
        if activity.shape[1] != 20:
            raise ValueError("Expected 20 pre-cutoff hourly observations")
        laws[condition] = transition(*labels(activity, 4), 4, start=8, prior=external).tolist()
    return {"donor_sha256":digest(source), "prefix_sha256":digest(prefix), "laws":laws}


def predict(laws, medium, activity, horizons):
    recent = np.asarray(activity, dtype=float)
    if recent.ndim != 1 or len(recent) < 4 or not np.isfinite(recent[-4:]).all():
        raise ValueError("Supply four consecutive hourly means of cytoplasmic/nuclear CDK2 reporter activity")
    if medium not in laws or not horizons or any(h <= 0 or int(h) != h for h in horizons):
        raise ValueError("Unknown medium or invalid whole-hour prediction horizon")
    if (recent[-4:] < 0).any():
        raise ValueError("Reporter ratios must be nonnegative")
    s, a = labels(recent[None, -4:], 4)
    origin = s[0,-1]*4 + a[0,-1]
    matrix = np.asarray(laws[medium])
    return {"medium":medium, "horizons_hours":list(horizons),
            "probability_low":[float(np.linalg.matrix_power(matrix, int(h))[origin,:4].sum()) for h in horizons]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    build = cmds.add_parser("calibrate")
    for arg in ("donor", "prefix", "output"):
        build.add_argument(arg, type=Path)
    run = cmds.add_parser("predict")
    run.add_argument("calibration", type=Path)
    run.add_argument("medium", choices=ARMS)
    run.add_argument("--history", type=float, nargs="+", required=True)
    run.add_argument("--hours", type=int, nargs="+", choices=(6,12), default=[6,12])
    args = parser.parse_args()
    if args.mode == "calibrate":
        save(args.output, calibrate(args.donor, args.prefix))
    else:
        print(json.dumps(predict(load(args.calibration)["laws"], args.medium, args.history, args.hours), indent=2))
