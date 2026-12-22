"""Calibrate a reference phase clock on a limited number of local completed cycles."""

import argparse
import csv
import hashlib
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.stats import fisk
from division_transfer_v2_benchmark import (
    Competitors,
    digest,
    features,
    logistic_fit,
    read,
    recipient,
    write,
)
from division_transfer_v2_model import division_probability, duration_model, landmarks


def pilot_adjust(model, source_cycles, pilot_cycles, *, all_phases=False, prior_count=2):
    """Update only log-locations from reference cells measured before the target is scored."""
    pilot = np.asarray(pilot_cycles)
    donor = np.asarray(source_cycles)
    if pilot.ndim != 2 or pilot.shape[1] != 3 or len(pilot) == 0 or np.any(pilot <= 0):
        raise ValueError("Pilot cells must have three positive measured phase durations.")
    delta = (
        np.log(np.median(pilot, axis=0) / np.median(donor, axis=0))
        * len(pilot)
        / (len(pilot) + prior_count)
    )
    if not all_phases:
        delta[:2] = 0
    return tuple((tuple(np.asarray(mu) + delta), cov) for mu, cov in model)


def order(identifier):
    return hashlib.sha256(identifier.encode()).digest()


def partition(rows, n_groups, one_per_group=False):
    groups = sorted({r[1] for r in rows}, key=order)[:n_groups]
    ranked = sorted(rows, key=lambda row: order(row[0]))
    if one_per_group:
        pilot = [next(row for row in ranked if row[1] == g) for g in groups]
    else:
        pilot = [row for row in ranked if row[1] in groups][:8]
    if len(pilot) != 8:
        raise ValueError("Frozen family split did not provide eight pilot cycles")
    return pilot, [row for row in ranked if row[1] not in groups]


def retinal(annotations, confirmations):
    with confirmations.open() as stream:
        confirmed = {
            r["CellName"]: r
            for r in csv.DictReader(stream)
            if r["isDaughter"] == "TRUE" and r["isDivided"] == "TRUE"
        }
    captures = defaultdict(list)
    with annotations.open() as stream:
        for r in csv.DictReader(stream):
            captures[r["CellName"]].append(r)
    for cell, rows in captures.items():
        if cell not in confirmed:
            raise ValueError("Missing confirmation of birth and division")
        if all(not r["CyclePhase"] for r in rows):
            continue
        frames = np.array([int(r["ImageID"]) for r in rows])
        phases = [r["CyclePhase"] for r in rows]
        phase_runs = [name for name, _ in groupby(phases)]
        if not np.all(np.diff(frames) == 1) or phase_runs != ["G1", "S", "G2"]:
            raise ValueError("Ambiguous frame sequence or noncontiguous phase labels")
        times = np.array([frames[0], frames[phases.index("S")], frames[phases.index("G2")], frames[-1]])
        if (times[-1] - times[0]) * 10 != float(confirmed[cell]["TrajectoryTime"]):
            raise ValueError("Incorrect frame cadence")
        yield cell, cell.split(".")[0], (np.diff(times) / 6).tolist()


def source_for(groups, release):
    matrix = np.concatenate(list(groups.values()))
    shape, _, scale = fisk.fit(matrix.sum(axis=1), floc=0)
    return {
        "groups": groups,
        "old_gamma": release,
        "selected_model": duration_model(groups, True, 0.5),
        "independent": duration_model(groups, False, 0),
        "logistic": logistic_fit(features(groups), 10),
        "hill": [shape, scale],
    }


def run(args):
    base = read(args.source)
    source = base
    if args.assay == "retinal":
        rows = list(retinal(args.annotations, args.confirmations))
        pilot, held = partition(rows, 3)
        # Distinct tissue types prevent accidental reuse of a historical retinal cell.
        source = source_for(
            {k: np.array(v) for k, v in base["groups"].items() if k != "RPE"}, base["old_gamma"]
        )
        raw_hash = {p.name: digest(p) for p in (args.annotations, args.confirmations)}
    else:
        rows = list(recipient(args.reference, "FUCCI"))
        pilot, _ = partition(rows, 8, one_per_group=True)
        held = list(recipient(args.annotations, "H2A"))
        raw_hash = {p.name: digest(p) for p in (args.annotations, args.reference)}
    original = Competitors(source)
    refs = np.asarray([r[2] for r in pilot])
    local = Competitors(source_for({"local": refs}, base["old_gamma"]))
    shifts = {
        "pilot_post_s": pilot_adjust(original.selected, original.d, refs),
        "pilot_post_s_unshrunk": pilot_adjust(original.selected, original.d, refs, prior_count=0),
        "pilot_all_phases": pilot_adjust(original.selected, original.d, refs, all_phases=True),
    }
    sealing = args.out.parent / (args.out.name.split("_predictions")[0] + "_weights.json")
    write(
        sealing,
        {
            "source_sha256": digest(args.source),
            "source_groups": sorted(source["groups"]),
            "raw_sha256": raw_hash,
            "pilot_ids": [[r[0], r[1]] for r in pilot],
            "pilot_hours": refs.tolist(),
            "test_groups": sorted({r[1] for r in held}),
            "selected_model": shifts["pilot_post_s"],
        },
    )

    def make(rows, calibrated):
        forecasts, events, cache = [], [], {}
        for cell, group, d in rows:
            for p, e, y in landmarks(d):
                key = (p, round(e, 7))
                visit = f"{cell}@{sum(p)+e:.4f}"
                if key not in cache:
                    pred = original.predict(*key)
                    if calibrated:
                        pred["source_history_clock"] = pred.pop("phase_history_model")
                        for n, score in local.predict(*key).items():
                            if n != "release_gamma":
                                pred["pilot_" + n] = score
                        for n, model in shifts.items():
                            pred["phase_history_model" if n == "pilot_post_s" else n] = (
                                division_probability(model, *key)
                            )
                    cache[key] = pred
                forecasts.append(
                    {"cell": cell, "group": group, "phase": len(p), "visit": visit, "pred": cache[key]}
                )
                events.append([visit, y])
        if len({r["visit"] for r in forecasts}) != len(events):
            raise ValueError("Duplicate visit")
        return {"forecasts": forecasts, "weights_sha256": digest(sealing if calibrated else args.source)}, events

    forecasts, events = make(held, True)
    write(args.out, forecasts)
    write(args.events, events)
    if args.assay == "retinal":
        allp, alle = make(rows, False)
        write(args.out.with_name("division_transfer_v2_retinal_all_predictions.json.gz"), allp)
        write(args.events.with_name("division_transfer_v2_retinal_all_events.json.gz"), alle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assay", choices=["intestinal", "retinal"])
    for n in ["source", "annotations", "out", "events", "reference", "confirmations"]:
        parser.add_argument("--" + n, type=Path, required=n not in ("reference", "confirmations"))
    args = parser.parse_args()
    run(args)
