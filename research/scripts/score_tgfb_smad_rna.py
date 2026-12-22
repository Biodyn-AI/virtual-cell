"""Compare sealed TGFβ–SMAD forecasts with the original parental-cell count matrix."""
import argparse
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha

SEALED = RESULTS / "tgfb_smad_donor_forecast_0.5.json.gz"
SEAL = "e913b6cf210734454aa69372784747bede2d50a0ff04e9d351f292ee95a398b3"


def normalize_counts(counts, method):
    counts = np.asarray(counts, dtype=float)
    require(counts.ndim == 2 and np.isfinite(counts).all() and counts.min() >= 0, "Invalid count matrix")
    if method == "median_ratio":
        common = counts[(counts > 0).all(axis=1)]
        require(len(common) > 0, "No shared positive reference genes")
        log_counts = np.log(common)
        factors = np.exp(np.median(log_counts - np.mean(log_counts, axis=1, keepdims=True), axis=0))
    else:
        require(method == "CPM", "Unknown normalization")
        library = counts.sum(axis=0)
        factors = library / np.median(library)
    require(np.isfinite(factors).all() and min(factors) > 0, "Invalid library size")
    return counts / factors, factors


def paired_summary(observed, prediction):
    require(observed and set(observed) <= set(prediction), "Missing receiving clocks")
    # Build a consensus at each clock before scoring. A third late culture does not upweight 24 hours.
    errors = {t: abs(float(np.mean(values)) - prediction[t]) for t, values in observed.items()}
    return dict(mae=float(np.mean(list(errors.values()))), clock_error=errors)


def summaries(registered, observed, dose):
    genes = {}
    for gene, clocks in observed.items():
        row = registered["genes"][gene]
        forecasts = {"model": row["predicted_log2"][str(dose)], "constant": [0.] * len(registered["minutes"]),
                     "empirical": row["empirical_high_log2"], "100pM": row["predicted_log2"]["100.0"]}
        forecasts = {arm: dict(zip(registered["minutes"], curve)) for arm, curve in forecasts.items()}
        errors = {arm: paired_summary(clocks, curve) for arm, curve in forecasts.items()}
        genes[gene] = dict(observed=clocks, errors=errors,
                           gain=errors["constant"]["mae"] - errors["model"]["mae"])
    reports = {}
    for label, selected in [("all", list(genes)), ("historical", sorted(set(genes) & set(registered["historical"])))]:
        require(selected, "Empty receiving panel")
        errors = {arm: float(np.mean([genes[g]["errors"][arm]["mae"] for g in selected]))
                  for arm in ("model", "constant", "empirical", "100pM")}
        times = sorted({t for g in selected for t in observed[g]})
        per_clock = {t: {arm: float(np.mean([genes[g]["errors"][arm]["clock_error"][t] for g in selected
                                             if t in observed[g]])) for arm in errors} for t in times}
        reports[label] = dict(count=len(selected), errors=errors, clocks=per_clock,
                              wins=[g for g in selected if genes[g]["gain"] > 1e-6],
                              gains_above_005=[g for g in selected if genes[g]["gain"] > .05])
    return dict(genes=genes, panels=reports)


def labels(directory, header):
    with gzip.open(directory / "held", "rt") as stream:
        meta = {row[0]: row[1:] for row in csv.reader(stream, delimiter="\t") if row and row[0] in
                ("!Sample_title", "!Sample_geo_accession")}
    by_gsm = dict(zip(meta["!Sample_geo_accession"], meta["!Sample_title"], strict=True))
    assigned = {}
    for package in ElementTree.parse(directory / "held-original-files.xml").findall(".//EXPERIMENT_PACKAGE"):
        gsm = package.find("EXPERIMENT").get("alias").split("_")[0]
        # Retrieve both submitted mate filenames. GEO and count columns use different naming systems.
        files = [f.get("filename", "") for f in package.findall(".//SRAFile")]
        mates = [re.fullmatch(r"(AS-\d+-LR-\d+)_R([12])\.fastq\.gz", f) for f in files]
        stems = {m.group(1) for m in mates if m}
        require(len(stems) == 1 and {m.group(2) for m in mates if m} == {"1", "2"}, "Unresolved physical library")
        name = stems.pop()
        match = re.fullmatch(r"MCF10A_RNA_seq, time point (\d+)h?, (solvent|TGF-beta1) treated, replication (\d+)",
                             by_gsm[gsm])
        require(match and (int(match[1]) == 0) == (match[2] == "solvent") and name not in assigned,
                "Unknown or duplicated sample")
        assigned[name] = dict(gsm=gsm, block=int(match[3]), minute=int(match[1])*60)
    require(set(header) == set(assigned) and len(assigned) == 16, "All physical count columns must resolve")
    return [assigned[name] for name in header]


def score(directory):
    require(sha(SEALED) == SEAL, "Changed frozen forecast")
    registered = read_json(SEALED)
    by_id = {v["id"]: g for g, v in registered["genes"].items()}
    path = directory / "held-counts.txt.gz"
    require(sha(path) == "0816bdf04655e50033932c42d56c76e82b6f5d4232db996479b03a6fb40e6ec2", "Changed published counts")
    indices, rows = {}, []
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        samples = labels(directory, header)
        for row in reader:
            require(len(row) == len(header) + 1, "Wrong count row length")
            gene = by_id.get(row[0].split(".")[0])
            if gene:
                require(gene not in indices, "Duplicate stable gene")
                indices[gene] = len(rows)
            rows.append([int(v) for v in row[1:]])
    raw = np.asarray(rows)
    controls = {s["block"]: j for j, s in enumerate(samples) if s["minute"] == 0}
    require(set(controls) == {1, 2, 3}, "Wrong solvent design")
    eligible = {g: i for g, i in indices.items() if min(raw[i, list(controls.values())]) >= 10}
    scores = {}
    for method in ("median_ratio", "CPM"):
        normalized, factors = normalize_counts(raw, method)
        log_abundance = np.log2(normalized + .5)
        observed = {g: defaultdict(list) for g in eligible}
        blocks = {b: {g: {} for g in eligible} for b in controls}
        for j, sample in enumerate(samples):
            minute, block = sample["minute"], sample["block"]
            if minute not in (180, 360, 720, 1440):
                continue
            for g, i in eligible.items():
                change = float(log_abundance[i, j] - log_abundance[i, controls[block]])
                observed[g][minute].append(change)
                blocks[block][g][minute] = [change]
        scores[method] = dict(summary=summaries(registered, observed, 200.),
                              block_panels={b: summaries(registered, o, 200.)["panels"] for b, o in blocks.items()},
                              size_factors=factors.tolist())
    return dict(samples=dict(zip(header, samples)), source_sha256=sha(path), original_names_sha256=sha(directory / "held-original-files.xml"),
                metadata_sha256=sha(directory / "held"), freeze_sha256=SEAL, scores=scores,
                excluded=sorted(set(registered["genes"]) - set(eligible)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    save(RESULTS / "tgfb_smad_freiburg_rna.json.gz", score(args.directory))
