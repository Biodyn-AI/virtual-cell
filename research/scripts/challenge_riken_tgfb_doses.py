"""Score a frozen receptor-dose RNA forecast in a single barcoded MCF10A experiment."""
import argparse
import csv
import gzip
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.io import mmread

from forecast_riken_tgfb_doses import OUT, TAG_DOSES
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import normalize_counts


FORECAST_SHA = "a236eefd9f05b13e8528c2eaea819c900d3040734e1adaea534ec8789454d5ad"
PREFIX = "GSM6593509_"
SOURCE_HASHES = {
    "matrix.mtx.gz":"077f66fcf86c7db5534b4845ca8f229e66afd59c2f22cdb5131a1df7f37dabeb",
    "barcodes.tsv.gz":"7644afc5c1529f0f6267a59711ac93c8f84cb2cef0dd47304dfeb2d0d1849430",
    "genes.tsv.gz":"796fb04286a670238e2254934abd5693dab92c26ce3be795570c346253c45a5d",
    "Concentration_GBC_annotation_Samples.csv.gz":"ef3232373e7b2f99ec54c59dd4b8bf0c40ba17dc70daa367ff01df0bfd6c1ab7",
}


def tag_columns(barcodes, annotations):
    index = {label:i for i,label in enumerate(barcodes)}
    require(len(index) == len(barcodes), "Duplicate matrix cell barcode")
    groups = defaultdict(list)
    seen = set()
    for row in annotations:
        cell, tag = row["Sample"], int(row["Values"])
        require(cell in index and cell not in seen, "Repeated or unmatched dose barcode")
        require(tag in TAG_DOSES and row["GBC_annot"] == f"GBC{tag}", "Unknown or conflicting dose tag")
        groups[TAG_DOSES[tag]].append(index[cell])
        seen.add(cell)
    return dict(groups)


def contrast(raw, scaled, doses, genes, predicted, ungated, low, high):
    left, right = doses.index(low), doses.index(high)
    values = {}
    for i,gene in enumerate(genes):
        if min(raw[i,left], raw[i,right]) < 10:
            continue
        values[gene] = dict(observed=log2((scaled[i,right]+.5)/(scaled[i,left]+.5)),
                            gated=predicted[str(high)][gene]-predicted[str(low)][gene],
                            ungated=ungated[gene] if low == 0 else 0.)
    return values


def scores(points, subsets):
    output = {}
    for group,members in subsets.items():
        by_dose = {}
        gains = defaultdict(list)
        for pair,records in points.items():
            eligible = {g:r for g,r in records.items() if g in members}
            require(eligible, "No measured RNA in enrolled group")
            mae = {model:mean(abs(r["observed"]-r.get(model,0.)) for r in eligible.values())
                   for model in ("constant","gated","ungated")}
            by_dose[pair] = dict(genes=len(eligible), **mae)
            for gene, row in eligible.items():
                gains[gene].append(abs(row["observed"])-abs(row["observed"]-row["gated"]))
        output[group] = dict(by_dose=by_dose,
                             mean_MAE={m:mean(r[m] for r in by_dose.values()) for m in ("constant","gated","ungated")},
                             gene_gain={g:dict(doses=len(v), mean=mean(v)) for g,v in sorted(gains.items())})
    return output


def run(folder):
    require(sha(OUT) == FORECAST_SHA, "Changed pre-data predictions")
    forecast = read_json(OUT)
    for name,digest in SOURCE_HASHES.items():
        require(sha(folder/(PREFIX+name)) == digest, "Changed raw RIKEN file: "+name)
    with gzip.open(folder/(PREFIX+"barcodes.tsv.gz"), "rt") as stream:
        barcodes = [line.strip() for line in stream]
    with gzip.open(folder/(PREFIX+"Concentration_GBC_annotation_Samples.csv.gz"), "rt") as stream:
        groups = tag_columns(barcodes, csv.DictReader(stream))
    doses = sorted(groups)
    require(doses == list(TAG_DOSES.values()), "Missing physical treatment arm")
    with gzip.open(folder/(PREFIX+"genes.tsv.gz"), "rt") as stream:
        features = list(csv.reader(stream,delimiter="\t"))
    by_id = defaultdict(list)
    for index,(ens,symbol) in enumerate(features):
        by_id[ens.split(".")[0]].append((index,symbol))
    ix, names, excluded = [], [], {}
    for gene, ens in forecast["ids"].items():
        hit = by_id[ens]
        if len(hit) != 1 or hit[0][1] != gene:
            excluded[gene] = [name for _,name in hit]
            continue
        ix.append(hit[0][0])
        names.append(gene)
    with gzip.open(folder/(PREFIX+"matrix.mtx.gz"), "rb") as stream:
        counts = mmread(stream).tocsc()
    require(counts.shape == (len(features),len(barcodes)) and counts.dtype.kind in "iu" and counts.data.min() >= 0,
            "Counts, features or matrix columns do not agree")
    # Each dose has a distinct set of tagged cells and one pooled library.
    pooled = np.column_stack([np.asarray(counts[:,groups[d]].sum(axis=1)).ravel() for d in doses])
    summaries = {}
    subsets = dict(all=names, historical=forecast["historical"], remainder=forecast["remainder"])
    total_records = {}
    for method in ("CPM","median_ratio"):
        scaled,factors = normalize_counts(pooled, method)
        summaries[method] = {"size_factors":factors.tolist()}
        total_records[method] = {}
        for comparison,pairs in (("vehicle",[(0,d) for d in doses[1:]]),
                                 ("adjacent_nonzero",list(zip(doses[1:-1],doses[2:])))):
            points = {f"{lo}_to_{hi}":contrast(pooled[ix],scaled[ix],doses,names,
                      forecast["predicted"],forecast["ungated"],lo,hi) for lo,hi in pairs}
            summaries[method][comparison] = scores(points, subsets)
            total_records[method][comparison] = points
    return dict(cells_by_pM={d:len(groups[d]) for d in doses}, unassigned_cells=len(barcodes)-sum(map(len,groups.values())),
                pooled_UMIs=pooled.sum(axis=0).tolist(), feature_count=len(features), identity_exclusions=excluded,
                records=total_records, summaries=summaries, forecast_sha256=FORECAST_SHA,
                source_sha256={PREFIX+k:v for k,v in SOURCE_HASHES.items()}, script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    args = parser.parse_args()
    save(RESULTS/"tgfb_riken_dose_transfer.json.gz", run(args.source_directory))
