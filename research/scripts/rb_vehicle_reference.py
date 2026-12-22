"""Test whether independent vehicle references transport a drug response across acquisitions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_source import FIXED, archive_rows, digest
from lineage_clock import load, save
from rb_time_transfer import CHANNELS, HASHES, PALBO, consensus_rounds

QUANTILES = [.05, .10, .50, .90, .95]


def correct(predicted_log2, donor, later):
    """Estimate treated signal in recipient units, then divide by its vehicle median."""
    donor, later = np.asarray(donor), np.asarray(later)
    for reference in (donor, later):
        if (reference.shape != (5,) or not np.isfinite(reference).all() or
                reference[0] <= 0 or np.min(np.diff(reference)) <= 0):
            raise ValueError("Expected five increasing positive vehicle quantiles")
    signal = donor[2] * np.exp2(predicted_log2)
    ratios = {"unchanged": signal / donor[2]}
    for i, label in ((0, "dim_q05"), (1, "dim_q10"), (3, "bright_q90"), (4, "bright_q95")):
        ratios[label] = signal * (later[i] / donor[i]) / later[2]
    for low, high, label in ((1, 3, "two_point_q10_q90"), (0, 4, "two_point_q05_q95")):
        pos = (signal - donor[low]) / (donor[high] - donor[low])
        mapped = later[low] + pos * (later[high] - later[low])
        ratios[label] = np.maximum(1., mapped) / later[2]
    return {label: np.log2(ratio) for label, ratio in ratios.items()}


def vehicle(raw, hour, index):
    accession, screen = FIXED[int(hour)]
    if digest(raw / f"LDS-{accession}.tar.gz") != HASHES[int(hour)]:
        raise ValueError("Unexpected Harvard source")
    wells = defaultdict(list)
    for row in archive_rows(raw, accession, screen):
        if row["DrugName"] == "DMSO":
            wells[row["well"]].append(float(row[CHANNELS[index]]))
    quantiles = {w: np.quantile(v, QUANTILES).tolist() for w, v in wells.items()}
    return {"quantiles_by_well": quantiles, "averaged": np.mean(list(quantiles.values()), axis=0).tolist()}


def evaluate(raw, prepared, forecast):
    plates = prepared["plates"]
    rounds = consensus_rounds(prepared)
    controls = {h: vehicle(raw, h, i) for h, i in rounds.items()}
    reports = {}
    for hour in ("48", "72"):
        def readings(h, drug, doses):
            return np.array([plates[h]["folds"][drug][d][rounds[h]] for d in doses])
        donor, later = controls["24"]["averaged"], controls[hour]["averaged"]
        by_drug = {}
        for drug, records in plates["24"]["folds"].items():
            if drug == "DMSO":
                continue
            doses = sorted(records.keys() & plates[hour]["folds"][drug].keys(), key=float)
            target = readings(hour, drug, doses)
            predictors = {"same_dose_24h": readings("24", drug, doses), "no_change": np.zeros(len(doses))}
            if drug == PALBO:
                curves = forecast["all_doses"]["forecasts"][hour]
                predictors.update({k: np.array([curves[d][k] for d in doses]) for k in curves[doses[0]]})
            scores = {}
            for method, predictions in predictors.items():
                scores[method] = {m: float(np.mean(abs(values - target)))
                                  for m, values in correct(predictions, donor, later).items()}
            by_drug[drug] = {"doses": doses, "scores": scores}
        calibration_drugs = sorted(set(by_drug) - {PALBO})
        transfer = {}
        for method in ("same_dose_24h", "no_change"):
            transfer[method] = {}
            for correction in by_drug[PALBO]["scores"][method]:
                errors = [by_drug[d]["scores"][method][correction] for d in calibration_drugs]
                omissions = [np.mean(errors[:i] + errors[i+1:]) for i in range(len(errors))]
                transfer[method][correction] = {"mae": float(np.mean(errors)),
                                                "omit_one_drug_range": [min(omissions), max(omissions)]}
        reports[hour] = {"by_drug": by_drug, "seven_other_drugs": transfer}
    return {"quantile_levels": QUANTILES, "control": controls, "rounds_zero_indexed": rounds, "hours": reports}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "plates", "frozen", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = evaluate(args.raw, load(args.plates), load(args.frozen))
    save(args.output, dict(**report, plates_sha256=digest(args.plates), frozen_sha256=digest(args.frozen)))
