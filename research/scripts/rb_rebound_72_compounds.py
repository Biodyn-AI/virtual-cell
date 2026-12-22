"""Validate two-dose calibration on seven compounds previously unscored at the 72-hour gate."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_source import digest
from lineage_clock import load, save
from rb_rebound_72 import CHANNELS, HASHES, INPUTS, PALBO, QUANTILES, anchored_curves, mean_error, measure_panels


def calibrate(doses, early, endpoints, vehicle):
    early = np.asarray(early)
    low, high = endpoints
    anchors = anchored_curves(doses, early, endpoints)
    bounded = np.clip(anchors["profile"], min(endpoints), max(endpoints))
    # Interpolate the change as a separate baseline that preserves interior deviations from a straight line.
    delta = np.interp(np.log(doses), np.log(doses[[0,-1]]), [low-early[0], high-early[-1]])
    return {"log_dose": anchors["log_dose"], "anchor_mean": anchors["mean"],
            "affine_shape": anchors["profile"], "bounded_shape": bounded,
            "half_bounded_shape": (bounded+anchors["log_dose"])/2, "shift_in_log_dose": np.clip(early+delta,0,1),
            "unchanged_profile": early, "vehicle": np.full_like(early,vehicle)}


def freeze(reference):
    gate_path = reference/"rb_growth_gate_frozen.json.gz"
    if digest(gate_path) != INPUTS[gate_path.name]:
        raise ValueError("Unknown 24-hour gate source")
    groups = defaultdict(list)
    for row in load(gate_path)["records"]:
        if row["drug"] != PALBO:
            groups[row["drug"]].append(row)
    profiles = {}
    for drug, records in groups.items():
        ordered = sorted(records, key=lambda r:r["dose"])
        doses = [r["dose"] for r in ordered]
        if len(doses)<4 or len(set(doses)) != len(doses):
            raise ValueError(f"Insufficient distinct interior doses for {drug}")
        profiles[drug] = {"doses": doses,
                          "early": {str(q): [r["fractions"]["pRB"][j] for r in ordered] for j,q in enumerate(QUANTILES)}}
    return {"origin_sha256":digest(gate_path), "profiles":profiles}


def score(raw, frozen):
    groups = frozen["profiles"]
    panels = measure_panels(raw, 72, {k:v["doses"] for k,v in groups.items()})
    all_scores = {}
    for j,q in enumerate(QUANTILES):
        by_round = {}
        for r in range(len(CHANNELS)):
            by_drug = {}
            for drug, row in groups.items():
                doses = np.array(row["doses"])
                observed = np.array([panels[drug]["fractions"][str(d)][j][r] for d in doses])
                pred = calibrate(doses, row["early"][str(q)], observed[[0,-1]], 1-q)
                by_drug[drug] = {
                    "observed":observed.tolist(), "predictions":{m:v.tolist() for m,v in pred.items()},
                    "mae":{m:mean_error(v[1:-1], observed[1:-1]) for m,v in pred.items()}}
            methods = next(iter(by_drug.values()))["mae"]
            by_round[str(r+1)] = {"by_drug":by_drug,
                    "macro_mae":{m:float(np.mean([v["mae"][m] for v in by_drug.values()])) for m in methods}}
        all_scores[str(q)] = by_round
    return {"outcomes":all_scores,"archive_sha256":HASHES[72], "panels":panels}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","score"))
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--frozen",type=Path)
    args=cli.parse_args()
    if args.stage=="freeze":
        report=freeze(args.source)
    else:
        if args.frozen is None or digest(args.frozen) != "569f15bd0e2c08f948042299df27bdf9599b9a0386d71e676052fb9af8ab28ad":
            cli.error("Supply the original frozen compound profiles")
        report=score(args.source,load(args.frozen))
        report["frozen_sha256"]=digest(args.frozen)
    save(args.output,report)
