"""Evaluate frozen 48/72-hour sustained production against other laboratories and later donor cultures."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from forecast_tgfb_sustained_rna import FREEZE
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import boston, geo_design, iowa_late
from score_tgfb_smad_rna import normalize_counts
from score_tgfb_transcription_occupancy import SOURCES, summarize_panel

SEAL = "45610ccccb3065bf9e289c0b2a47c0eabc94bfe44863ef3c61be5da6474f5848"
HGNC = "84ddffcbdb7761b065c8c45e4fc7f626c3bf055b3ab054dbf039ac738a935170"


def sequenced(directory, study, hour, ids):
    counts = study == "Freiburg"
    path = directory / ("freiburg-raw.gz" if counts else SOURCES["GSE122093"][0])
    if counts:
        registration = read_json(RESULTS / "tgfb_smad_freiburg_rna.json.gz")
        expected = registration["source_sha256"]
        samples = registration["samples"]
        names = [next(n for n, x in samples.items() if x["block"] == b and x["minute"] == t)
                 for t in (0, hour * 60) for b in (1, 2)]
        gsms = [samples[n]["gsm"] for n in names]
    else:
        expected = SOURCES["GSE122093"][1]
        sample = geo_design(directory / "GSE122093-design.gz")
        by_title = dict(zip(sample["!Sample_title"][0], sample["!Sample_geo_accession"][0], strict=True))
        names = [f"{group}_{r}" for group in ("control", f"{hour // 24}D") for r in (1, 2, 3)]
        gsms = [by_title[n.lower()] for n in names]
    require(sha(path) == expected and len(set(gsms)) == len(names), "Wrong source or reused culture")
    by_id = {v: k for k, v in ids.items()}
    indices, rows = {}, []
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        # Freiburg has no leading identifier header, unlike the submitted named-gene FPKM table.
        columns = [header.index(n) + int(counts) for n in names]
        for row in reader:
            gene = by_id.get(row[0].split(".")[0]) if counts else row[0]
            if gene in ids:
                require(gene not in indices, "Duplicate target identity")
                indices[gene] = len(rows)
            rows.append([int(row[j]) if counts else float(row[j]) for j in columns])
    raw = np.array(rows)
    require(np.isfinite(raw).all() and raw.min() >= 0, "Invalid abundance")
    normalized, factors = normalize_counts(raw, "median_ratio") if counts else (raw, np.ones(len(names)))
    log = np.log2(normalized + (.5 if counts else .1))
    n = len(names) // 2
    observed = {g: {hour * 60: (log[i, n:] - log[i, :n]).tolist()} for g, i in indices.items()
                if raw[i, :n].min() >= (10 if counts else 1)}
    return observed, dict(source_sha256=expected, samples=dict(zip(names, gsms, strict=True)),
                          factors=factors.tolist(), table_rows=len(rows))


def score(directory, hgnc):
    require(sha(FREEZE) == SEAL, "Changed signed 48/72-hour forecasts")
    frozen = read_json(FREEZE)
    ids = frozen["ids"]
    roster = {g: {"id": gene_id} for g, gene_id in ids.items()}
    old = read_json(RESULTS / "tgfb_smad_iowa_boston_rna.json.gz")["assessments"]
    # The original HGNC snapshot is unavailable on this server. Verify every common 24-hour
    # measurement against the older immutable score before using the independent snapshot at 48/72 h.
    early, _ = boston(directory, hgnc, roster, expected_hgnc=HGNC)
    for g, reference in old["Boston_4h_24h"]["original"]["genes"].items():
        require(early[g][1440] == reference["observed"]["1440"], "Boston probe mapping changed")
    boston_values, boston_evidence = boston(directory, hgnc, roster, ((2880, "TGF_day_2"), (4320, "TGF_day_3")), HGNC)
    require(boston_evidence["source_sha256"] == old["Boston_4h_24h"]["evidence"]["source_sha256"], "Changed array")
    output = {}
    wins = {48: [], 72: []}
    for study, dose in (("Freiburg", 200.), ("Iowa", 200.), ("Boston", 400.), ("GSE122093", 160.)):
        output[study] = {}
        for ix, hour in enumerate((48, 72)):
            if study == "Boston":
                observations, evidence = boston_values, boston_evidence
            elif study == "Iowa":
                observations, evidence = iowa_late(directory, roster, hour)
            else:
                observations, evidence = sequenced(directory, study, hour, ids)
            forecasts = frozen["predictions"][str(dose)]
            records = {g: dict(paired_log2=row[hour * 60], prediction={key: curve[ix] for key, curve in forecasts[g].items()})
                       for g, row in observations.items()}
            panels = dict(all89=sorted(set(records) - {"MYC"}),
                          historical16=sorted(set(records) & set(frozen["historical"])),
                          supported=sorted(g for g in records if g != "MYC" and frozen["gains"][g] != 0), MYC=["MYC"])
            reports = {label: summarize_panel(records, genes, "sustained") for label, genes in panels.items()}
            output[study][hour] = dict(records=records, panels=reports, evidence=evidence)
            if study != "GSE122093":
                wins[hour].append(set(reports["all89"]["gains_above_005"]))
    return dict(cohorts=output, external_intersection_gt005={hour: sorted(set.intersection(*sets)) for hour, sets in wins.items()},
                forecast_sha256=SEAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("hgnc", type=Path)
    args = parser.parse_args()
    save(RESULTS / "tgfb_sustained_rna_transfer.json.gz", score(args.directory, args.hgnc))
