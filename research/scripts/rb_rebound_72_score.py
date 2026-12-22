"""Grade a frozen set of forecasts on the 72-hour plate, including label uncertainty."""
import argparse
from pathlib import Path

import numpy as np

from hms48_source import digest
from lineage_clock import load, save
from rb_rebound_72 import CHANNELS, HASHES, QUANTILES, SIGNALS, anchored_curves, mean_error, measure


def paired_gap(rounds, a, b):
    delta = [scores[a] - scores[b] for scores in rounds.values()]
    return {"min": min(delta), "max": max(delta), "wins": sum(v<0 for v in delta),
            "ties": sum(v==0 for v in delta), "pairs": len(delta)}


def grade(predictions, target):
    return {name: mean_error(curve, target) for name, curve in predictions.items()}


def two_anchor_scores(doses, from24, from48, observed):
    endpoints = observed[[0,-1]]
    scores = {}
    curves = {}
    for day, forecasts in ((24,from24), (48,from48)):
        for method in ("observed", "fraction_hill", *SIGNALS):
            reference = forecasts[method]
            conditional = anchored_curves(doses, reference, endpoints)
            curves[f"anchor_profile__{day}__{method}"] = conditional["profile"]
            curves[f"unadjusted__{day}__{method}"] = np.array(reference)
    curves.update(log_dose=conditional["log_dose"], anchor_mean=conditional["mean"])
    for name, curve in curves.items():
        scores[name] = mean_error(curve[1:-1], observed[1:-1])
    return {"mae": scores, "predictions": {k:v.tolist() for k,v in curves.items()},
            "scored_doses": doses[1:-1].tolist(), "released_endpoints": endpoints.tolist()}


def score(raw, frozen):
    doses = np.array(frozen["doses"])
    plate72 = measure(raw, 72, doses)
    plate48 = frozen["plate48"]
    origin = str(frozen["registered_rounds"]["48"])
    outcomes = {}
    comparisons = [("native_scale", "occupancy"), ("native_scale__g1_once", "occupancy__g1_once"),
                   ("native_scale__g1_once", "observed__half_once"),
                   ("native_scale__g1_once", "native_scale__half_once"),
                   ("native_scale__g1_once", "fraction_hill__half_once"),
                   ("native_scale__g1_once", "vehicle")]
    for j,q in enumerate(QUANTILES):
        curves = frozen["predictions"][str(q)]
        day1, day3, conditional, matrix = {}, {}, {}, {}
        for r in range(len(CHANNELS)):
            key = str(r+1)
            y48, y72 = [np.array([p["fractions"][str(d)][j][r] for d in doses]) for p in (plate48,plate72)]
            day1[key] = grade(curves["24_to_48"],y48)
            day3[key] = grade(curves["24_to_72"],y72)
            conditional[key] = two_anchor_scores(doses,curves["24_to_72"],curves["48_to_72"][origin],y72)
            for early_round,pred in curves["48_to_72"].items():
                matrix[f"{early_round}_{key}"] = grade(pred,y72)
        day2 = {str(i+1):matrix[f"{origin}_{i+1}"] for i in range(len(CHANNELS))}
        pairs = {}
        for name, scores in (("24_to_48",day1), ("24_to_72",day3), ("48_to_72",day2), ("48_to_72_all_pairs",matrix)):
            pairs[name] = {f"{a} minus {b}":paired_gap(scores,a,b) for a,b in comparisons}
        outcomes[str(q)] = {"24_to_48":day1, "24_to_72":day3, "48_to_72":day2, "48_to_72_all_pairs":matrix,
                            "two_anchor":conditional, "paired_gaps":pairs}
    return {"plate72":plate72, "archive_72_sha256": HASHES[72], "outcomes":outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checksum = digest(args.frozen)
    if checksum != "19f609c57c08c851dda0c5ab7fc1480daf94a6e284b1625bc7425829a28b64af":
        parser.error("Supply the original frozen predictions")
    report = score(args.raw, load(args.frozen))
    report["frozen_sha256"] = checksum
    save(args.output, report)
