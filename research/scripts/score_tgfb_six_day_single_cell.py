"""Evaluate six-day RNA forecasts on Boston's separate parental MCF10A single-cell assay."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import normalize_counts
from score_tgfb_transcription_occupancy import summarize_panel

DAYS = (0, 4, 5, 6)
FORECAST = RESULTS / "tgfb_six_day_native_forecasts.json.gz"
ARRAY = RESULTS / "tgfb_six_day_native_transfer.json.gz"


def pairwise_log(counts, sizes):
    require(counts.shape == sizes.shape == (2,) and np.min(counts) >= 0 and np.min(sizes) > 0, "Bad UMI pair")
    scaled = counts * np.mean(sizes) / sizes
    return np.log2((scaled[1] + .5)/(scaled[0] + .5))


def evaluate_counts(matrix, indices, freeze, arrays, historical):
    sizes = matrix.sum(axis=0)
    normalized, factors = normalize_counts(matrix, "median_ratio")
    by_day = {}
    for j, day in enumerate(DAYS[1:], 1):
        by_day[day] = {}
        ix = freeze["minutes"].index(day * 1440)
        array = arrays[str(day)]["records"]
        for method in ("whole_library", "median_ratio"):
            records = {}
            for g, i in indices.items():
                if min(matrix[i, [0, j]]) < 10:
                    continue
                pred = {name: curve[g][ix] for name, curve in freeze["models"].items()}
                diff = (pairwise_log(matrix[i, [0, j]], sizes[[0, j]]) if method == "whole_library" else
                        np.log2((normalized[i, j] + .5) / (normalized[i, 0] + .5)))
                records[g] = dict(paired_log2=[diff], prediction={"constant": 0., **pred})
            common = sorted((set(records) & set(array)) - {"MYC"})
            groups = dict(all=sorted(set(records) - {"MYC"}), historical=sorted(set(records) & set(historical)),
                          MYC=["MYC"], common=common)
            panels = {k: summarize_panel(records, genes, "native_weighted") for k, genes in groups.items()}
            a = np.array([array[g]["paired_log2"][0] for g in common])
            b = np.array([records[g]["paired_log2"][0] for g in common])
            by_day[day][method] = dict(records=records, panels=panels,
                matched_array=summarize_panel(array, common, "native_weighted"), common=common,
                spearman=float(spearmanr(a,b).statistic), sign_agreement=int(np.sum(np.sign(a)==np.sign(b))),
                below_floor=sorted(set(indices)-set(records)))
    return by_day, factors


def score(directory):
    plan = ROOT / "docs/TGFB_SIX_DAY_SINGLE_CELL_PLAN.md"
    source = directory / "GSE200981_scRNAseq_processed.tsv.gz"
    design = directory / "GSE200981_series_matrix.txt.gz"
    require(sha(FORECAST) == "926e0055d3b9a9fbd1fd63c5ecacbecee98f638b89a9ed00e1bc5b29e108c18a" and
            sha(ARRAY) == "b384a1abe4a1338b7ce88e5436321ba3002547d98c7b9747deb0f9dd00fe5efb" and
            sha(source) == "de6e971ffd4f4d5a99521e6ada61295b3ed38115a57b8d4f79109bf18c6a2365" and
            sha(design) == "44d18bc4ba4a7e14f5985dff967e2e2265a2a23947582e2049b4ce436cac143b",
            "Unexpected model, comparison or receiving count source")
    freeze, arrays = read_json(FORECAST), read_json(ARRAY)["cohorts"]["Boston"]
    historical = read_json(RESULTS / "tgfb_sustained_rna_forecasts.json.gz")["historical"]
    registry = read_json(RESULTS / "flat90_protocol_challenge_registration.json.gz")["identity"]
    by_symbol = {"MYC": "MYC"}
    for gene, entry in registry.items():
        for symbol in entry["accepted_symbols"]:
            require(by_symbol.setdefault(symbol, gene) == gene, "Ambiguous registered alias")
    meta = geo_design(design)
    lookup = {title: (gsm, tag) for title, gsm, tag in zip(meta["!Sample_title"][0], meta["!Sample_geo_accession"][0],
                                                          meta["!Sample_description"][0], strict=True)}
    samples = {day: lookup[("Untreated_Control" if day == 0 else f"TGF_day_{day}") + " [scRNA-seq]"] for day in DAYS}
    counts, detected, indices, stored_symbols = [], {}, {}, {}
    with gzip.open(source, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        columns = [[j for j, name in enumerate(header) if name.endswith("_" + samples[d][1])] for d in DAYS]
        require(len(set(header)) == len(header) and all(columns), "Overlapping cells or missing sample")
        for row in reader:
            if row[0].startswith(("ERCC-", "__")):
                continue
            chunks = [np.asarray([int(row[j]) for j in group]) for group in columns]
            require(all(v.min() >= 0 for v in chunks), "Negative UMI")
            g = by_symbol.get(row[0])
            if g is not None:
                require(g not in indices, "More than one target source row")
                indices[g] = len(counts)
                stored_symbols[g] = row[0]
                detected[g] = [int((v > 0).sum()) for v in chunks]
            counts.append([v.sum() for v in chunks])
    matrix = np.asarray(counts)
    sizes = matrix.sum(axis=0)
    by_day, factors = evaluate_counts(matrix, indices, freeze, arrays, historical)
    return dict(outcomes=by_day, samples={d: dict(gsm=samples[d][0],tag=samples[d][1],cells=len(columns[j]),
                                  total_UMI=int(sizes[j])) for j,d in enumerate(DAYS)}, native_forecast_sha256=sha(FORECAST),
                source_sha256=sha(source), design_sha256=sha(design), array_sha256=sha(ARRAY), plan_sha256=sha(plan),
                detected_cells=detected, physical_symbols=stored_symbols, matrix_rows=len(matrix),
                unmapped=sorted(set(freeze["models"]["native_full"])-set(indices)), median_ratio_factors=factors.tolist(),
                target_UMI={g: matrix[i].tolist() for g,i in indices.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    save(RESULTS / "tgfb_six_day_single_cell_transfer.json.gz", score(parser.parse_args().directory))
