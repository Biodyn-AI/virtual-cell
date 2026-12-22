"""Measure how a published course's choice of asynchronous controls affects RNA forecasts."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from reentry_bj_transfer import DESIGN, FUTURE, PREFIX, SERIES, assay, sample_design
from reentry_expression import SENTINELS, digest, read_json
from reentry_second_day import forecasts
from score_reentry_expression import geo_table


def control_sets(design):
    early = ("05_0262", "05_0263", "05_0264")
    later = ("05_0331", "05_0364")
    if {sample for sample, (arm, _) in design.items() if arm == "async"} != set(early + later):
        raise ValueError("Unexpected asynchronous scan inventory")
    return {"early": early, "later": later, "pooled": early + later}


def control_contrasts(raw, genes, design, sets):
    allowed = set(genes)
    mapping = {r["ID"]: r["Gene symbol"] for r in geo_table(raw / "GPL571.annot.gz")
               if r["Gene symbol"] in allowed}
    profiles = defaultdict(list)
    with (raw / SERIES).open() as stream:
        table = csv.reader(stream, delimiter="\t")
        names = next(table)[1:]
        next(table)
        numbers = {scan: i for i, scan in enumerate(names, start=1)}
        selected = sorted({numbers[k] for k, (arm, hour) in design.items() if arm == "async" or hour == 0.})
        for row in table:
            if row[0] in mapping:
                profiles[mapping[row[0]]].append([float(row[j]) for j in selected])
    at = {scan: selected.index(i) for scan, i in numbers.items() if i in selected}
    output = {}
    for arm in ("serum", "thymidine"):
        zero = [at[k] for k, sample in design.items() if sample == (arm, 0.)]
        output[arm] = {}
        for name, scans in sets.items():
            idx = [at[k] for k in scans]
            # Match the original probe order of operations: subtract each
            # probe's own zero-hour sample mean before aggregating by gene.
            contrasts = []
            for gene in genes:
                probes = np.asarray(profiles[gene])
                contrasts.append(np.median(probes[:, idx].mean(1) - probes[:, zero].mean(1)))
            output[arm][name] = np.array(contrasts)
    return output


def change_reference(fixed, clock, stock, steady, coefficients):
    simple = forecasts(PREFIX, stock[:, np.isin(clock, PREFIX)], steady, FUTURE)
    dense = forecasts(clock, stock, steady, FUTURE)
    predictions = fixed.copy()
    for name in fixed:
        if name in simple:
            predictions[name] = simple[name]
        if name.startswith("dense_"):
            predictions[name] = dense[name.removeprefix("dense_")]
    inputs = np.column_stack([steady, stock[:, np.isin(clock, PREFIX[1:])]])
    predictions["donor_regression"] = inputs @ coefficients
    predictions["donor_half_return"] = .5 * (fixed["donor_increment"] + simple["relax_6"])
    return predictions


def analyze(raw, reference, frozen):
    lock = read_json(frozen)
    for path in (raw / SERIES, raw / DESIGN, raw / "GPL571.annot.gz", reference / "hgnc.tsv"):
        if digest(path) != lock["sources"][path.name]:
            raise ValueError("Receiving source changed: " + path.name)
    genes = lock["genes"]
    observed_hours, observed = assay(raw, reference, 32.)
    prefix = (observed_hours >= 0) & (observed_hours <= 24)
    future = observed_hours > 24.
    if not np.array_equal(observed_hours[future], FUTURE):
        raise ValueError("Forecast clock mismatch")
    design = sample_design(raw / DESIGN)
    sets = control_sets(design)
    controls = control_contrasts(raw, genes, design, sets)
    panels = {"all": np.ones(len(genes), dtype=bool), "cycle": np.isin(genes, SENTINELS)}
    report = {}
    for arm, alternatives in controls.items():
        full = np.stack([observed[arm][g] for g in genes])
        fixed = {k: np.array(v) for k, v in lock["predictions"][arm].items()}
        report[arm] = {"median_absolute_early_later_control_difference": float(np.median(abs(alternatives["early"] - alternatives["later"])))}
        for name, steady in alternatives.items():
            pred = change_reference(fixed, observed_hours[prefix], full[:, prefix], steady, np.array(lock["donor_coefficients"]))
            if name == "pooled" and max(np.max(abs(v - fixed[k])) for k, v in pred.items()) > 1.0e-5:
                raise ValueError("Pooled reconstruction diverges from the archived forecasts")
            report[arm][name] = {p: {k: np.mean(abs(full[keep][:, future] - v[keep]), axis=0).tolist()
                                     for k, v in pred.items()} for p, keep in panels.items()}
    return {"status": "post-score reference sensitivity", "forecast_sha256": digest(frozen),
            "genes": {p: int(keep.sum()) for p, keep in panels.items()}, "hours": FUTURE.tolist(),
            "control_scans": sets, "mae_by_hour": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "giotti", "frozen", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.raw, args.giotti, args.frozen))
