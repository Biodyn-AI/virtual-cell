"""Register Harvard fluorescence rounds without test drug and score held-time RB predictions."""
import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from hms48_source import FIXED, archive_rows, digest
from lineage_clock import load, save

HASHES = {24: "f2a78c8963136ede67a59639ed0be4078af4abb50ac6b4790ad9c633917a5b20",
          48: "a12edd4240f37df4ef297574cdf86e116fa5ac8d9cda0ac60cb8e751ade9fdcd",
          72: "554a0d51c6d0ef57f231f2b9052ae0ae02090dfcea6d25c8b9ae1080eea1e79f"}
CHANNELS = [f"Cy3_{i:04d}" for i in range(1, 8)]
PALBO = "Palbociclib"
PRB = 1
FROZEN_SHA = "c257e50f9c4166183fa1271cf8ab3eaef2fc3258e1fa812a0d24382d9a47cb66"
PLATES_SHA = "fd77d869dbc0589d24d81a0eb02e5a53044d4d87c6f00356edc1ff2391aa509f"


def extract(raw, hour, accession, screen):
    archive = raw / f"LDS-{accession}.tar.gz"
    if digest(archive) != HASHES[hour]:
        raise ValueError(f"Unexpected archive for {hour} hours")
    nuclei = defaultdict(list)
    identities = set()
    for row in archive_rows(raw, accession, screen):
        cell = (row["well"], row["Field"], row["Cell no."])
        if cell in identities:
            raise ValueError(f"Duplicate cell on {screen}: {cell}")
        identities.add(cell)
        condition = (row["DrugName"], str(float(row["Conc"])), row["well"])
        nuclei[condition].append([float(row[c]) for c in CHANNELS])
    groups, wells = defaultdict(list), defaultdict(dict)
    for (drug, dose, well), cells in sorted(nuclei.items()):
        median = np.median(cells, axis=0)
        if not np.isfinite(median).all() or np.min(median) <= 0:
            raise ValueError(f"Invalid marker medians in {screen} {well}")
        groups[drug, dose].append(median)
        wells[drug].setdefault(dose, {})[well] = {"nuclei": len(cells), "median": median.tolist()}
    vehicle = np.mean(groups["DMSO", "0.0"], axis=0)
    folds = defaultdict(dict)
    for (drug, dose), medians in groups.items():
        folds[drug][dose] = np.log2(np.mean(medians, axis=0) / vehicle).tolist()
    return {"folds": dict(folds), "wells": dict(wells), "nuclei": len(identities)}


def register(donor, later, omit=None):
    drugs = sorted((donor.keys() & later.keys()) - {PALBO, "DMSO", omit})
    left, right, weights = [], [], []
    for drug in drugs:
        common = sorted(donor[drug].keys() & later[drug].keys(), key=float)
        if not common:
            raise ValueError(f"No shared dose for {drug}")
        left.extend(donor[drug][d] for d in common)
        right.extend(later[drug][d] for d in common)
        weights.extend([1. / len(common)] * len(common))
    weights = np.asarray(weights) / len(drugs)

    def standardized(rows):
        ranks = rankdata(rows, axis=0)
        centered = ranks - weights @ ranks
        norms = np.sqrt(weights @ (centered ** 2))
        if np.min(norms) <= 0:
            raise ValueError("A constant channel has no rank fingerprint")
        return centered / norms

    similarity = (weights[:, None] * standardized(left)).T @ standardized(right)
    objectives = []
    for assignment in permutations(range(len(CHANNELS))):
        objective = float(np.mean(similarity[np.arange(len(CHANNELS)), assignment]))
        objectives.append((objective, assignment))
    best, assignment = max(objectives)
    alternatives = {i + 1: max(s for s, a in objectives if a[PRB] == i) for i in range(7)}
    return {"drugs": drugs, "conditions": len(left), "objective": best,
            "best_assignment": list(assignment), "pRB_round": assignment[PRB] + 1,
            "best_objective_by_pRB_round": alternatives, "correlations": similarity.tolist()}


def prepare(raw, previous):
    plates = {str(h): extract(raw, h, *ids) for h, ids in FIXED.items()}
    verified = {str(float(r["dose"])): r["measured_pRB_ratio"] for r in load(previous)["records"]
                if r["drug"] == PALBO}
    actual = plates["24"]["folds"][PALBO]
    if set(actual) != set(verified):
        raise ValueError("Different calibration doses in the original labeled workbook")
    max_difference = max(abs(2 ** actual[d][PRB] - fold) for d, fold in verified.items())
    if max_difference > 1e-5:
        raise ValueError(f"Round differs from original 24-hour workbook: {max_difference}")
    registrations = {}
    for hour in ("48", "72"):
        earlier, later = plates["24"]["folds"], plates[hour]["folds"]
        matched = register(earlier, later)
        registrations[hour] = {"all": matched,
                               "without_drug": {d: register(earlier, later, d) for d in matched["drugs"]}}
    return {"plates": plates, "registration": registrations, "archives": HASHES,
            "source_24h_max_fold_difference": max_difference,
            "labeled_reference_sha256": digest(previous)}


def consensus_rounds(prepared):
    """Require each evaluated reference drug to give the same registration when withheld."""
    rounds = {"24": PRB}
    for hour, registration in prepared["registration"].items():
        full = registration["all"]["pRB_round"]
        if any(r["pRB_round"] != full for r in registration["without_drug"].values()):
            raise ValueError("Reference drugs require distinct leave-one-out registrations")
        rounds[hour] = full - 1
    return rounds


def calibrate_amplitude(predicted, observed):
    predicted, observed = np.asarray(predicted), np.asarray(observed)
    ends = [0, -1]
    norm = predicted[ends] @ predicted[ends]
    if norm <= 0:
        raise ValueError("Cannot calibrate amplitude on zero endpoint predictions")
    factor = float(np.clip((predicted[ends] @ observed[ends]) / norm, 0., 3.))
    return factor, predicted * factor


def error_bounds(native, hill, targets):
    per_round = np.mean(abs(targets - np.asarray(native)[:, None]) -
                        abs(targets - np.asarray(hill)[:, None]), axis=0)
    return {"min_native_minus_hill": float(np.min(per_round)),
            "max_native_minus_hill": float(np.max(per_round)), "by_round": per_round.tolist()}


def score(prepared, frozen):
    groups = prepared["plates"]
    doses = sorted(groups["24"]["folds"][PALBO], key=float)
    logs = np.log10([float(d) for d in doses])

    def observed(hour):
        return np.array([groups[hour]["folds"][PALBO][d] for d in doses])

    registered = {h: r["all"]["pRB_round"] - 1 for h, r in prepared["registration"].items()}
    reports = {}
    for hour in ("48", "72"):
        actual = observed(hour)
        rows = frozen["all_doses"]["forecasts"][hour]
        predictions = {m: np.array([rows[d][m] for d in doses]) for m in rows[doses[0]]}
        predictions["same_dose_24h"] = observed("24")[:, PRB]
        if hour == "72":
            predictions["same_dose_48h_registered"] = observed("48")[:, registered["48"]]
        scores = {}
        for col in range(len(CHANNELS)):
            target = actual[:, col]
            scores[col + 1] = dict(full={}, endpoints_calibrated={}, endpoint_scales={})
            for method, pred in predictions.items():
                scores[col + 1]["full"][method] = float(np.mean(abs(pred - target)))
                if np.any(pred[[0, -1]]):
                    factor, adjusted = calibrate_amplitude(pred, target)
                    scores[col + 1]["endpoint_scales"][method] = factor
                else:
                    # Constant vehicle response remains available with either measurement budget.
                    adjusted = pred
                scores[col + 1]["endpoints_calibrated"][method] = float(np.mean(abs(adjusted[1:-1] - target[1:-1])))
            interp = np.interp(logs, logs[[0, -1]], target[[0, -1]])
            scores[col + 1]["endpoints_calibrated"]["endpoint_interpolation"] = float(np.mean(abs(interp[1:-1] - target[1:-1])))
        reports[hour] = {"registered_round": registered[hour] + 1, "scores_by_round": scores,
                         "bounds": {m: error_bounds(predictions[m], predictions["hill"], actual)
                                    for m in predictions if m.startswith("native")},
                         "observed_log2_folds_by_dose_and_round": actual.tolist(),
                         "predicted_log2_folds_by_method": {m: v.tolist() for m, v in predictions.items()}}
    return {"doses_um": doses, "hours": reports}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "score"])
    for name in ("source", "reference", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        report = prepare(args.source, args.reference)
    else:
        if digest(args.reference) != FROZEN_SHA or digest(args.source) != PLATES_SHA:
            cli.error("Unexpected donor forecasts or prepared plates")
        report = score(load(args.source), load(args.reference))
        report.update(prepared_sha256=digest(args.source), forecasts_sha256=digest(args.reference))
    save(args.out, report)
