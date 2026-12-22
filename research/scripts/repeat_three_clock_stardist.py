"""Prospectively select and independently check a published whole-field nuclear detector."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from repeat_three_clock_count import plane


def normalize(raw, quantile):
    low, high = np.percentile(raw, [1, quantile])
    return ((raw.astype(np.float32) - low) / max(5.0, high - low)).astype(np.float32)


def held_reference(roster):
    dates = sorted({row["date"] for row in roster})
    selected = []
    for i, date in enumerate(dates):
        fields = sorted((r["field"] for r in roster if r["date"] == date),
                        key=lambda field: hashlib.sha256((date + field).encode()).digest())
        for j, field in enumerate(fields[2:4]):
            selected.append({"date": date, "field": field, "hour": 12 * ((i + j) % 3)})
    return selected


def agreement(observed, inferred):
    observed, inferred = np.asarray(observed), np.asarray(inferred)
    if observed.shape != inferred.shape or not len(observed) or observed.sum() == 0:
        raise ValueError("Both readers must cover the same reference fields")
    diff = inferred - observed
    mae = float(abs(diff).mean())
    bias = float(diff.sum() / observed.sum())
    within = int((abs(diff) <= 2).sum())
    return {"mae": mae, "bias_fraction": bias, "within_two": within,
            "accepted": bool(mae <= max(1.0, 0.1 * observed.mean()) and abs(bias) <= .1
                             and within >= len(observed) * 5 / 6)}


def model(folder):
    from stardist.models import StarDist2D

    return StarDist2D(None, name="versatile", basedir=folder / "public_reader/weights")


def detect(network, raw, scale, quantile):
    # The original package applies input scaling and transforms its detected coordinates back.
    _, details = network.predict_instances(normalize(raw, quantile), scale=scale,
                                          n_tiles=(2, 2), show_tile_progress=False,
                                          verbose=False, return_labels=False)
    return details["points"]


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def fit(folder):
    directory = folder / "public_reader"
    roster = json.loads((folder / "metadata_roster.json").read_text())
    dump(directory / "fresh_roster.json", held_reference(roster))
    refs = []
    for name in ("calibration_reference", "check_reference"):
        refs.extend(json.loads((folder / "calibration" / (name + ".json")).read_text()))
    network = model(folder)
    alternatives = []
    for scale, quantile in itertools.product((1, 2), (99.8, 99.95)):
        outcomes = []
        for r in refs:
            raw = plane(folder, r["date"], r["field"], r["hour"])
            centers = detect(network, raw, scale, quantile)
            outcomes.append({"date": r["date"], "field": r["field"], "hour": r["hour"],
                             "reference": r["reviewed_count"], "detected": len(centers)})
        alternatives.append({"scale": scale, "quantile": quantile, "images": outcomes,
                             "total_error": sum(abs(x["reference"] - x["detected"]) for x in outcomes)})
        print(scale, quantile, alternatives[-1]["total_error"], flush=True)
        dump(directory / "calibration_progress.json", alternatives)
    winner = min(alternatives, key=lambda a: a["total_error"])
    dump(directory / "frozen_choice.json", {"choice": winner, "compared": alternatives})


def check(folder):
    directory = folder / "public_reader"
    refs = json.loads((directory / "fresh_counts.json").read_text())
    fields = json.loads((directory / "fresh_roster.json").read_text())
    if [{k:r[k] for k in ("date","field","hour")} for r in refs] != fields:
        raise ValueError("Independent check changed physical identities")
    chosen = json.loads((directory / "frozen_choice.json").read_text())["choice"]
    network = model(folder)
    pairs = []
    for r in refs:
        centers = detect(network, plane(folder, r["date"], r["field"], r["hour"]),
                         chosen["scale"], chosen["quantile"])
        pairs.append({**r, "detected": len(centers), "detected_points_yx": centers.tolist()})
    result = agreement([r["reviewed_count"] for r in pairs], [r["detected"] for r in pairs])
    dump(directory / "independent_check.json", {**result, "images": pairs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("action", choices=("fit", "check"))
    args = cli.parse_args()
    {"fit": fit, "check": check}[args.action](args.folder)
