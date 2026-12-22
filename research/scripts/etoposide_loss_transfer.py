"""Test transfer of a measured lethal-fraction trajectory to separate live-cell counts."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from death_benchmark_counts import DIRECT, checked
from hms48_source import digest
from lineage_clock import load, save

DEATH = ("41589_2024_1584_MOESM17_ESM.xlsx", "a96bb500f9b6b6740c3fd1665314384283296fe2be44a0f953008731a53ef8bc")
CASES = {"WT_24_72": ("extended5a", "WT", 24, 72),
         "WT_45_94": ("figure2c", "WT", 45, 94), "KO_45_94": ("figure2c", "KO", 45, 94)}


def survival_integral(times, viable, start, end):
    if not times[0] <= start < end <= times[-1] or np.any(np.diff(times) <= 0):
        raise ValueError("Survival integration requires ordered observations spanning the interval")
    grid = np.r_[start, times[(times > start) & (times < end)], end]
    fractions = np.interp(grid, times, viable)
    if not np.isfinite(fractions).all() or np.any((fractions <= 0) | (fractions > 1)):
        raise ValueError("Expected a viable fraction in (0, 1]")
    return np.sum(np.diff(grid) * (fractions[1:] + fractions[:-1]) / 2)


def predict(times, fractions, origin, endpoint, initial_live, current_live):
    early = survival_integral(times, fractions, 0., origin)
    late = survival_integral(times, fractions, origin, endpoint)
    initial, current, final = np.interp([0, origin, endpoint], times, fractions)
    birth = max(0., (np.log(current_live / initial_live) - np.log(current / initial)) / early)
    surviving = current_live * final / current
    return {"arrest_and_loss": surviving, "early_birth_and_loss": surviving * np.exp(birth * late),
            "half_birth_and_loss": surviving * np.exp(0.5 * birth * late)}


def death_series(raw):
    book = load_workbook(checked(raw, DEATH), read_only=True, data_only=True)
    try:
        rows = list(book["ExData 7a-b"].values)
    finally:
        book.close()
    observations = {}
    for genotype, label, header, end in (("WT", "U2OS", 3, 19), ("KO", "U2OSp53KO", 20, 37)):
        if rows[header][14] != label + " + non-targeting sgRNA":
            raise ValueError("Unexpected reference death assay")
        field = rows[header + 1:end]
        times = np.array([r[1] for r in field], float)
        fractions = 1 - np.array([r[14:20] for r in field], float).T
        if fractions.shape != (6, len(times)):
            raise ValueError("Expected six reference experiments")
        observations[genotype] = (times, fractions)
    return observations


def count_points(raw, assay, genotype, allowed_hours):
    sheet, start, width, label, unit = (
        ("ExData 5a", 12, 2, "5000 nM", 24) if assay == "extended5a" else
        ("Fig. 2c", 2 if genotype == "WT" else 5, 3, "U2OS" if genotype == "WT" else "U2OSp53KO", 1))
    book = load_workbook(checked(raw, DIRECT[assay]), read_only=True, data_only=True)
    recorded = {}
    try:
        for row in book[sheet].values:
            if row[1] in ("Time (hours)", "Time (days)") and row[start] != label:
                raise ValueError("Unexpected count-column identity")
            if isinstance(row[1], (int, float)) and row[1] * unit in allowed_hours:
                recorded[row[1] * unit] = np.array(row[start:start + width], float)
    finally:
        book.close()
    if set(recorded) != set(allowed_hours):
        raise ValueError("Missing count clock")
    return recorded


def donor_fold(raw, assay, origin, endpoint):
    # Each complete WT historical culture is distinct from the receiving case.
    clocks = [0, 24, 72, 144] if assay == "extended5a" else [0, 45, 94]
    points = count_points(raw, assay, "WT", clocks)
    series = np.log(np.stack([points[h] for h in clocks])).T
    changes = [np.interp(endpoint, clocks, r) - np.interp(origin, clocks, r) for r in series]
    return float(np.exp(np.mean(changes)))


def freeze(raw, benchmark):
    assays = death_series(raw)
    if digest(benchmark) != "4dd07e11966ee05a83f12fe4a2bc9f5a3749b5523a7278bafe6dfe75cddc000a":
        raise ValueError("Unrecognized preceding Stanford benchmark")
    earlier = load(benchmark)["direct"]
    cases = {}
    for name, (assay, genotype, origin, endpoint) in CASES.items():
        prefix = count_points(raw, assay, genotype, [0, origin])
        other = "extended5a" if assay == "figure2c" else "figure2c"
        peer = donor_fold(raw, other, origin, endpoint)
        forecasts = []
        for i, (initial, start) in enumerate(zip(prefix[0], prefix[origin])):
            pred = {"persistence": start, "early_trend": start * (start / initial) ** ((endpoint - origin) / origin),
                    "other_WT_count_course": start * peer}
            if genotype == "KO":
                pred["matched_WT_count_course"] = start * donor_fold(raw, assay, origin, endpoint)
            if genotype == "WT":
                pred["stanford_loss"] = earlier[assay]["replicates"][i]["pred"]["physical_loss"]
            for source, (times, fractions) in assays.items():
                projections = [predict(times, v, origin, endpoint, initial, start) for v in fractions]
                for method in projections[0]:
                    # Equal donor experiments on the log-fold scale, before seeing the target.
                    key = method if source == genotype else "other_genotype_" + method
                    pred[key] = float(np.exp(np.mean([np.log(row[method]) for row in projections])))
            forecasts.append({"start_count": start, "predictions": pred})
        cases[name] = forecasts
    return {"cases": cases, "sources": {key: pair[1] for key, pair in DIRECT.items()},
            "lethal_fraction_source": DEATH[1], "benchmark_sha256": digest(benchmark)}


def score(raw, frozen):
    cases = {}
    for name, (assay, genotype, _, endpoint) in CASES.items():
        truth = count_points(raw, assay, genotype, [endpoint])[endpoint]
        rows = frozen["cases"][name]
        metrics = {}
        for method in rows[0]["predictions"]:
            pred = np.array([r["predictions"][method] for r in rows])
            metrics[method] = float(np.mean(abs(np.log2((pred + .01) / (truth + .01)))))
        cases[name] = {"observed": truth.tolist(), "log2_mae": metrics}
    return {"cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    for key in ("raw", "reference", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        report = freeze(args.raw, args.reference)
    else:
        if digest(args.reference) != "e44016c4dbbdb8e32fef8a43e1a79941a21ecead18b086f1caa9eff0dfbbc035":
            parser.error("Unexpected frozen live-count predictions")
        report = score(args.raw, load(args.reference))
    save(args.output, dict(**report, reference_sha256=digest(args.reference)))
