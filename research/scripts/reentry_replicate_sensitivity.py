"""Sensitivity of previously scored RNA forecasts to quiescent references and replicate weighting."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import tarfile
import warnings

import numpy as np

from phase_clock_transfer import write_json
from reentry_context import async_methods
from reentry_expression import digest, read_json
from reentry_wi38 import HOURS, log_abundance, paired_ensembles
from score_reentry_expression import geo_table


def relative_to(reference, measurements):
    # Fit each library's size factor using only this branch's quiescent
    # reference. Mean log abundance makes this identical to the pooled assay
    # when both reference columns are supplied.
    return log_abundance(reference, measurements) - log_abundance(reference, reference).mean(1, keepdims=True)


def wi38_libraries(raw, genes):
    # Keep the original Ensembl identifiers (including versions) for counting.
    # This sensitivity restricts scoring to the ORIGINAL enrolled gene list.
    with gzip.open(raw / "hgnc.tsv", "rt") as stream:
        mapping = defaultdict(set)
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["status"] == "Approved" and row["ensembl_gene_id"]:
                mapping[row["ensembl_gene_id"]].add(row["symbol"])
    libraries = {}
    with tarfile.open(raw / "wi38-counts.tar") as archive:
        for item in archive:
            match = re.fullmatch(r"GSM\d+_KVP_\d+_(A|Q|3hR|6hR)_rep([12])_gene_counts.txt.gz", item.name)
            if match:
                key = (match[1], int(match[2]))
                if key in libraries:
                    raise ValueError("Repeated library")
                with gzip.open(archive.extractfile(item), "rt") as stream:
                    libraries[key] = {g: int(n) for g, n in csv.reader(stream, delimiter="\t") if g.startswith("ENSG")}
    ids = sorted(libraries["Q", 1])
    gene_rows = defaultdict(list)
    for i, label in enumerate(ids):
        symbols = mapping[label.split(".")[0]]
        if len(symbols) == 1:
            gene_rows[next(iter(symbols))].append(i)
    if any(len(gene_rows[g]) != 1 for g in genes):
        raise ValueError("Frozen symbol mapping has changed")
    matrix = {state: np.array([[libraries[state, r][g] for r in (1, 2)] for g in ids])
              for state in ("A", "Q", "3hR", "6hR")}
    return matrix, [gene_rows[g][0] for g in genes]


def wi38_sensitivity(raw, lock, model):
    fixed = {k: np.asarray(v) for k, v in lock["forecasts"].items()}
    counts, ix = wi38_libraries(raw, lock["genes"])
    report = {}
    for label, before, after in (("original_pooled", [0, 1], [0, 1]),
                                  ("A_to_Q1_T_to_Q2", [0], [1]), ("A_to_Q2_T_to_Q1", [1], [0])):
        amplitude = relative_to(counts["Q"][:, before], counts["A"])[ix].mean(1)
        observed = np.stack([relative_to(counts["Q"][:, after], counts[s])[ix] for s in ("3hR", "6hR")], axis=1)
        forecasts = fixed.copy()
        forecasts.update({"async_" + k: v for k, v in async_methods(amplitude, model, HOURS).items()})
        for family in ("two", "async_only"):
            aq, gu = lock["coefficients"][family]
            for gating, gate in (("flat", np.ones(2)), ("linear", HOURS / 6.)):
                forecasts[f"giotti_{family}_{gating}"] = aq * amplitude[:, None] * gate + gu * fixed["gu_wi38_serum"]
        if label == "original_pooled" and any(np.max(abs(forecasts[k] - fixed[k])) > 2.e-6 for k in fixed):
            raise ValueError("Pooled reconstruction does not match the original fitted forecasts")
        truth = {"mean": observed.mean(2), "rep1": observed[:, :, 0], "rep2": observed[:, :, 1]}
        report[label] = {rep: {k: np.mean(abs(y - p), axis=0).tolist() for k, p in forecasts.items()}
                         for rep, y in truth.items()}
    return report


def gu_profiles(titles, probes, mapping):
    # The Gu arrays already contain paired log2 ratios to the corresponding
    # biological zero-hour reference. Keep the three ratios independently.
    columns = defaultdict(dict)
    for i, title in enumerate(titles):
        match = re.fullmatch(r"Human (2091|WI-38) fibroblasts, (EGF|PDGF|FGF|Serum) treatment, ([\d.]+)hr, replicate ([123])", title)
        if not match:
            raise ValueError(title)
        arm = columns[match[1] + "_" + match[2]]
        key = int(match[4]), float(match[3])
        if key in arm:
            raise ValueError("Duplicated Gu replicate/time")
        arm[key] = i
    by_gene = defaultdict(list)
    for row in probes:
        if not row or row[0].startswith("!"):
            break
        if row[0] in mapping:
            by_gene[mapping[row[0]]].append([np.nan if s.lower().strip() in ("", "na", "nan", "null") else float(s) for s in row[1:]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        profiles = {g: np.nanmedian(rows, axis=0) for g, rows in by_gene.items()}
    output = {}
    for name, lookup in columns.items():
        hours = sorted({h for r, h in lookup})
        indices = [[lookup[r, h] for h in hours] for r in (1, 2, 3)]
        output[name] = (hours, {g: v[indices] for g, v in profiles.items()})
    return output


def gu_sensitivity(raw, lock):
    eligible = set(lock["genes"]) - {"PTGS2", "ACTN1"}
    mapping = {r["ID"]: r["Gene symbol"] for r in geo_table(raw / "GPL3279.annot.gz") if r["Gene symbol"] in eligible}
    with gzip.open(raw / "iyer-GSE3901_series_matrix.txt.gz", "rt") as stream:
        rows = csv.reader(stream, delimiter="\t")
        titles = next(row[1:] for row in rows if row and row[0] == "!Sample_title")
        next(row for row in rows if row and row[0] == "!series_matrix_table_begin")
        next(rows)
        profiles = gu_profiles(titles, rows, mapping)
    complete = {arm: {g for g, v in measured.items() if np.isfinite(v).all()}
                for arm, (_, measured) in profiles.items()}
    common = set.intersection(*complete.values())
    report = {}
    for arm, (hours, measured) in profiles.items():
        stimulus = arm.split("_")[1]
        panel = lock["gu"][stimulus]
        if hours != panel["hours"]:
            raise ValueError("Gu clocks differ from the original panel")
        curves = {k: np.asarray(v) for k, v in panel["methods"].items()}
        report[arm] = {}
        for subset, genes in (("arm_complete", complete[arm]), ("all_eight_complete", common)):
            indices = [i for i, g in enumerate(lock["genes"]) if g in genes]
            y = np.stack([measured[lock["genes"][i]] for i in indices])
            forecasts = {k: .5 * p[indices] for k, p in paired_ensembles(curves, stimulus).items()}
            forecasts["constant"] = np.zeros((len(indices), len(hours)))
            report[arm][subset] = {
                "genes": len(indices), "hours": hours,
                "mae": {k: {"replicate": np.mean(abs(y - p[:, None]), axis=(0, 2)).tolist(),
                            "pooled": float(np.mean(abs(y.mean(1) - p)))} for k, p in forecasts.items()},
            }
    return report


def analyze(raw, wi, context):
    lock, gu = read_json(wi), read_json(context)
    model_path = context.parent / "reentry_expression_frozen.json.gz"
    for name in ("hgnc.tsv", "wi38-counts.tar"):
        if digest(raw / name) != lock["inputs"][name]:
            raise ValueError("WI-38 input changed: " + name)
    for name in ("iyer-GSE3901_series_matrix.txt.gz", "GPL3279.annot.gz"):
        if digest(raw / name) != gu["inputs"][name]:
            raise ValueError("Gu input changed: " + name)
    if digest(model_path) != lock["inputs"][model_path.name]:
        raise ValueError("Donor model changed")
    return {"status": "post-score sensitivity", "wi38_sha256": digest(wi), "gu_sha256": digest(context),
            "wi38_genes": len(lock["genes"]), "wi38_hours": HOURS.tolist(),
            "wi38_mae_at_hour": wi38_sensitivity(raw, lock, read_json(model_path)), "gu": gu_sensitivity(raw, gu)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "wi38_forecast", "context_forecast", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.raw, args.wi38_forecast, args.context_forecast))
