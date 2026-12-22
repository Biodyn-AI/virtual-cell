"""Score the frozen effective SMAD–RNA response on two independent parental-cell cohorts."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from forecast_tgfb_transcription_occupancy import FORECAST
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import normalize_counts

SEAL = "86575b79e519b7940fbb2b434b224bb6f8edf0f490e6aae247e62349cf6ae7ed"
SOURCES = {
    "GSE122093": ("GSE122093_process_genes.fpkm_table.txt.gz",
                  "d0678af0df80e16116a349f0f7e6700887217996d4e5146d280ee195318012d4"),
    "GSE89152": ("GSE89152_raw_gene_counts.txt.gz",
                 "ce669fc19a9a358abf2028acf13f0ef835cad73093fa1e37db573c84015276a2"),
}


def summarize_panel(rows, genes, model="shared_occupancy"):
    """Weight genes equally after averaging their paired log fold changes."""
    require(genes, "Empty scoring panel")
    predictions = {arm: np.array([rows[gene]["prediction"][arm] for gene in genes])
                   for arm in rows[genes[0]]["prediction"]}
    observations = np.array([rows[gene]["paired_log2"] for gene in genes])
    errors = {arm: np.abs(observations.mean(axis=1) - values) for arm, values in predictions.items()}
    gains = errors["constant"] - errors[model]
    return dict(count=len(genes), mae={arm: np.mean(values) for arm, values in errors.items()},
                replicate_mae={arm: np.abs(observations - values[:, None]).mean(axis=0).tolist()
                               for arm, values in predictions.items()},
                gains_above_005=[g for g, gain in zip(genes, gains, strict=True) if gain > .05])


def cohort(directory, study, freeze):
    table, expected = SOURCES[study]
    path = directory / table
    require(sha(path) == expected, "Changed receiving expression table")
    metadata = directory / f"{study}-design.gz"
    design = geo_design(metadata)
    samples = dict(zip(design["!Sample_title"][0], design["!Sample_geo_accession"][0], strict=True))
    fpkm = study == "GSE122093"
    groups = ("control", "12h") if fpkm else ("TGFB_KO_Day0_Replicate", "TGFB_KO_Day1_Replicate")
    replicate_count = 3 if fpkm else 2
    names = [f"{group}_{rep}" for group in groups for rep in range(1, replicate_count + 1)]
    selected = {name: samples[name.replace("TGFB_KO", "TGFB_Induction")] for name in names}
    require(len(set(selected.values())) == len(names), "A physical sample was reused")
    symbols = freeze["source_ids"]
    by_id = {v: k for k, v in symbols.items()}
    require(len(by_id) == len(symbols), "Ambiguous registered gene identifier")
    indices, rows = {}, []
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        require(all(header.count(name) == 1 for name in names), "Missing or ambiguous physical column")
        columns = [header.index(name) for name in names]
        for row in reader:
            gene_id = row[0]
            gene = gene_id if gene_id in symbols else by_id.get(gene_id.split(".")[0])
            if gene is not None:
                require(gene not in indices, "Ambiguous receiving gene")
                indices[gene] = len(rows)
            rows.append([float(row[j]) if fpkm else int(row[j]) for j in columns])
    raw = np.asarray(rows)
    require(np.isfinite(raw).all() and raw.min() >= 0, "Invalid receiving quantification")
    eligible = {g: i for g, i in indices.items() if min(raw[i, :replicate_count]) >= (1 if fpkm else 10)}
    scores = {}
    for method in (["FPKM"] if fpkm else ["median_ratio", "CPM"]):
        normalized, factors = (raw, np.ones(len(names))) if fpkm else normalize_counts(raw, method)
        log = np.log2(normalized + (.1 if fpkm else .5))
        changes = log[:, replicate_count:] - log[:, :replicate_count]
        records = {}
        for g, i in sorted(eligible.items()):
            models = {arm: preds[g][0] for arm, preds in freeze["predictions"][study].items() if g in preds}
            records[g] = dict(paired_log2=changes[i].tolist(), prediction={"constant": 0., **models})
        panels = {"all89": sorted(set(records) - {"MYC"}),
                  "historical16": sorted(set(records) & set(freeze["historical"])), "MYC": ["MYC"]}
        scores[method] = dict(records=records, panels={k: summarize_panel(records, v) for k, v in panels.items()},
                              size_factors=factors.tolist())
    return dict(samples=selected, rows=len(raw), missing=sorted(set(symbols) - set(indices)),
                below_baseline_floor=sorted(set(indices) - set(eligible)),
                scores=scores, table_sha256=expected, design_sha256=sha(metadata))


def score(directory):
    require(sha(FORECAST) == SEAL, "Changed sealed donor-only forecasts")
    freeze = read_json(FORECAST)
    previous = RESULTS / "bohn_quiescent_rna_independent_score.json.gz"
    bohn = read_json(previous)
    curves = freeze["predictions"]["known_quiescent"]
    retrospective = {}
    for ix, clock in enumerate(("3", "6")):
        observed = bohn["curves"][clock]["DESeq_coefficient"]["observed_treated_vs_control_log2"]["MYC"]
        retrospective[clock] = dict(observed=observed, prediction={arm: v["MYC"][ix] for arm, v in curves.items()})
    return dict(forecast_sha256=SEAL, cohorts={study: cohort(directory, study, freeze) for study in SOURCES},
                known_quiescent_MYC=retrospective, known_quiescent_source_sha256=sha(previous))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    save(RESULTS / "tgfb_occupancy_independent_transfer.json.gz", score(parser.parse_args().directory))
