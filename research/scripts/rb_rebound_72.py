"""Freeze time-transfer forecasts and compare 72-hour Harvard marker fractions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from hms48_source import archive_rows, digest, FIXED
from lineage_clock import load, save
from rb_rebound_challenge import QUANTILES, dose_signal, fit_hill
from rb_rebound_model import activation, native_observer, transfer
from rb_time_transfer import CHANNELS, FROZEN_SHA, HASHES, PALBO, PLATES_SHA, consensus_rounds


SIGNALS = ("native_scale", "occupancy", "hill", "unit_hill", "native_floor")
INPUTS = {
    "rb_response_frozen.json.gz": FROZEN_SHA,
    "rb_growth_gate_frozen.json.gz": "d930a606b13a3ed6accc3609902fd2c82d88f6481be29f08f1dce5400f60a4a8",
    "rb_time_transfer_plates.json.gz": PLATES_SHA,
    "rb_rebound_frozen.json.gz": "00319b3dfd20b1ddb6953cd942809ee8e031de71d4f534e20a7031a75952a160",
    "rb_rebound_scores.json.gz": "283900cd7c22b1e3065a19c10bd8ec036402d2ae9d8a6be96590142d7252e096",
    "rb_phase_total_validation.json": "e25e03bb6d719afea42525ee88ab80548a3d2561e7e789556bcdef93ec5c6137",
}


def measure_panels(raw, hour, by_drug):
    """Pool vehicle nuclei for thresholds; give physical wells equal weight per dose."""
    accession, screen = FIXED[hour]
    if digest(raw / f"LDS-{accession}.tar.gz") != HASHES[hour]:
        raise ValueError(f"Unexpected archive for hour {hour}")
    wells = defaultdict(list)
    identities = set()
    for row in archive_rows(raw, accession, screen):
        if row["DrugName"] != "DMSO" and row["DrugName"] not in by_drug:
            continue
        identity = row["well"], row["Field"], row["Cell no."]
        if identity in identities:
            raise ValueError(f"Duplicate nucleus at {identity}")
        identities.add(identity)
        wells[row["DrugName"], float(row["Conc"]), row["well"]].append([float(row[c]) for c in CHANNELS])
    vehicle = np.concatenate([v for key, v in wells.items() if key[0] == "DMSO"])
    thresholds = np.quantile(vehicle, QUANTILES, axis=0)
    fractions, counts, well_ids = defaultdict(list), defaultdict(list), defaultdict(list)
    for (drug, dose, well), values in sorted(wells.items()):
        cells = np.array(values)
        if not np.isfinite(cells).all():
            raise ValueError(f"Invalid nucleus intensity at {well}")
        key = (drug, str(dose))
        fractions[key].append(np.array([(cells > threshold).mean(axis=0) for threshold in thresholds]))
        counts[key].append(len(values))
        well_ids[key].append(well)
    panels = {}
    for drug, doses in by_drug.items():
        if {d for name,d in fractions if name == drug} != {str(d) for d in doses}:
            raise ValueError(f"{drug} doses do not match the early panel")
        keys = {"vehicle": ("DMSO", "0.0"), **{str(d): (drug, str(d)) for d in doses}}
        panels[drug] = {"fractions": {k:np.mean(fractions[v], axis=0).tolist() for k,v in keys.items()},
                        "cells_per_well": {k:counts[v] for k,v in keys.items()},
                        "wells": {k:well_ids[v] for k,v in keys.items()}, "thresholds": thresholds.tolist()}
    return panels


def measure(raw, hour, doses):
    return measure_panels(raw, hour, {PALBO: doses})[PALBO]


def forecast(doses, starting, start_vehicle, target_vehicle, signals, recruitment, days):
    """Fit from a single known profile; use the same observation map for all signal models."""
    curves = {"observed": starting, "fraction_hill": fit_hill(doses, starting, start_vehicle)}
    for name, (early, late) in signals.items():
        curves[name] = native_observer(early, late, starting, start_vehicle)
    predictions = {"vehicle": np.full_like(starting, target_vehicle),
                   "half_vehicle_symmetric": (starting + target_vehicle)/2}
    for name, curve in curves.items():
        predictions[name] = curve
        for label, recovery in (("half", .5), ("g1", recruitment)):
            first = transfer(curve, target_vehicle, recovery)
            predictions[f"{name}__{label}_once"] = first
            if days == 2:
                predictions[f"{name}__{label}_twice"] = transfer(first, target_vehicle, recovery)
    return predictions


def anchored_curves(doses, profile, endpoints):
    doses, profile = np.asarray(doses), np.asarray(profile)
    if np.shape(endpoints) != (2,) or doses.shape != profile.shape or np.any(np.diff(doses) <= 0) or min(doses) <= 0:
        raise ValueError("Expected increasing doses, matching reference and two target endpoints")
    low, high = endpoints
    straight = np.interp(np.log(doses), np.log(doses[[0,-1]]), endpoints)
    span = profile[-1] - profile[0]
    # Anchor orientation comes from the measured target; a flat early profile has no usable shape.
    shape = straight if abs(span) < 1e-8 else np.clip(low + (high-low)*(profile-profile[0])/span, 0, 1)
    return {"log_dose": straight, "mean": np.full_like(straight, .5*(low+high)), "profile": shape}


def mean_error(prediction, target):
    return float(np.mean(np.abs(np.asarray(prediction) - target)))


def blot_forecasts(reference, fit, recruitment):
    source = json.loads((reference/"rb_phase_total_validation.json").read_text())["series"]["Zhang/MCF10A"]
    if source["hours"][:2] != [24, 48]:
        raise ValueError("The Zhang donor series clocks have changed")
    total_fold = source["observed"][1] / source["observed"][0]
    blot = load(reference/"rb_rebound_scores.json.gz")["blot"]["C"]
    variants = {}
    for variant, rows in blot.items():
        early, target = rows["phospho_actin"][1:3]
        predictions = {"persistence": early, "initial": 1., "half_toward_initial": .5*(early+1.),
                       "MCF7_G1": float(transfer(early, 1., recruitment)), "Zhang_total_only": early*total_fold}
        for method in SIGNALS:
            first, second = [dose_signal(fit, method, hour, [.5])[0] for hour in (24,48)]
            predictions[method] = early * second/first
            predictions["Zhang_total__"+method] = predictions[method] * total_fold
        variants[variant] = {"observed24": early, "observed48": target,
            "Herrera_total_fold": rows["total_actin"][2]/rows["total_actin"][1],
            "Herrera_phospho_over_total_fold": rows["phospho_total"][2]/rows["phospho_total"][1],
            "predictions": predictions, "abs_log2_error": {m:float(abs(np.log2(v/target))) for m,v in predictions.items()}}
    return {"Zhang_total_fold": total_fold, "variants": variants}


def freeze(raw, reference):
    for name, checksum in INPUTS.items():
        if digest(reference/name) != checksum:
            raise ValueError(f"Unexpected input {name}")
    fit = load(reference/"rb_response_frozen.json.gz")
    gate = load(reference/"rb_growth_gate_frozen.json.gz")
    donor = load(reference/"rb_rebound_frozen.json.gz")
    rounds = consensus_rounds(load(reference/"rb_time_transfer_plates.json.gz"))
    recruitment = donor["mcf7"]["Palbociclib_G1"]["own_recruitment"]
    records = sorted((r for r in gate["records"] if r["drug"] == PALBO), key=lambda r:r["dose"])
    doses = np.array([r["dose"] for r in records])
    plate48 = measure(raw, 48, doses)
    predictions = {}
    for j,q in enumerate(QUANTILES):
        early = np.array([r["fractions"]["pRB"][j] for r in records])
        start_vehicle = gate["vehicle"]["fractions"]["pRB"][j]
        def signals(start, end):
            return {m: (dose_signal(fit,m,start,doses), dose_signal(fit,m,end,doses)) for m in SIGNALS}
        day1 = forecast(doses, early, start_vehicle, 1-q, signals(24,48), recruitment, 1)
        both = forecast(doses, early, start_vehicle, 1-q, signals(24,72), recruitment, 2)
        second_day = {}
        for r in range(len(CHANNELS)):
            known = np.array([plate48["fractions"][str(d)][j][r] for d in doses])
            control = plate48["fractions"]["vehicle"][j][r]
            from48 = forecast(doses, known, control, 1-q, signals(48,72), recruitment, 1)
            learned = activation(early, known, control)
            from48["observed__learned_once"] = transfer(known, 1-q, learned)
            from48["linear_trend"] = np.clip(2*known-early, 0, 1)
            from48["damped_trend"] = np.clip(known+.5*(known-early), 0, 1)
            second_day[str(r+1)] = {k:v.tolist() for k,v in from48.items()}
        predictions[str(q)] = {"24_to_48": {k:v.tolist() for k,v in day1.items()},
            "24_to_72": {k:v.tolist() for k,v in both.items()}, "48_to_72": second_day}
    return {"doses": doses.tolist(), "registered_rounds": {k:v+1 for k,v in rounds.items()},
            "recruitment": recruitment, "source_hashes": INPUTS, "archive_48_sha256": HASHES[48],
            "plate48": plate48, "predictions": predictions, "blot": blot_forecasts(reference,fit,recruitment)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save(args.output, freeze(args.raw, args.reference))
