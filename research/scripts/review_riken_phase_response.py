"""Decompose the chronic dose response into phase composition and within-phase expression."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from challenge_riken_tgfb_doses import FORECAST_SHA, OUT, PREFIX, SOURCE_HASHES, tag_columns
from score_benary_phase_balance import MARKERS, PHASES, classify
from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha


def mixture(counts, totals):
    """Separate changes in RNA mass by phase from changes in expression within phases."""
    require(np.all(totals > 0) and np.all(counts > 0) and totals.shape == counts.shape[1:],
            "Missing physical RNA in phase contrast")
    fraction = counts / totals
    weights = totals / totals.sum(axis=1,keepdims=True)
    basal = fraction[:,0] @ weights[0]
    marginal = np.log2((fraction[:,1] @ weights[1])/basal)
    composition = np.log2((fraction[:,0] @ weights[1])/basal)
    standardized = np.log2((fraction[:,1] @ weights[0])/basal)
    return marginal, composition, standardized


def run(folder):
    require(sha(OUT) == FORECAST_SHA, "Changed numerical forecast")
    forecasts = read_json(OUT)
    for name,digest in SOURCE_HASHES.items():
        require(sha(folder/(PREFIX+name)) == digest, "Changed raw source "+name)
    with gzip.open(folder/(PREFIX+"barcodes.tsv.gz"), "rt") as stream:
        barcodes = [line.strip() for line in stream]
    with gzip.open(folder/(PREFIX+"Concentration_GBC_annotation_Samples.csv.gz"), "rt") as stream:
        groups = tag_columns(barcodes, csv.DictReader(stream))
    doses = sorted(groups)
    columns = [i for d in doses for i in groups[d]]
    arm = np.repeat(np.arange(len(doses)), [len(groups[d]) for d in doses])
    with gzip.open(folder/(PREFIX+"genes.tsv.gz"), "rt") as stream:
        features = list(csv.reader(stream,delimiter="\t"))
    labels = pd.Index([symbol for _,symbol in features])
    ids = {gene:index for index,(ens,gene) in enumerate(features) if forecasts["ids"].get(gene)==ens}
    require(len(ids)==len(forecasts["ids"]), "Gene identities changed")
    with gzip.open(folder/(PREFIX+"matrix.mtx.gz"), "rb") as stream:
        counts = mmread(stream).tocsc()[:,columns].astype(np.int32).tocsr()
    markers = pd.read_csv(MARKERS, sep="\t").groupby("phase").gene.agg(list).to_dict()
    excluded = set(ids) | {"MYC","C-MYC","c-Myc"}
    for gene,entry in read_json(REG)["genes"].items():
        if gene in ids:
            excluded.update(entry["accepted_symbols"])
    unique = ~labels.duplicated(keep=False)
    calls, roster = classify(counts[unique],labels[unique],markers,excluded)
    require(not excluded.intersection(roster["S"]+roster["G2M"]), "Outcome leaked into phase classifier")
    group = 3*arm+calls
    incidence = sparse.csr_matrix((np.ones(len(calls),dtype=np.int64),(np.arange(len(calls)),group)),
                                  shape=(len(calls),3*len(doses)))
    pooled = (counts @ incidence).toarray().reshape(len(labels),len(doses),3)
    cells = np.bincount(group,minlength=3*len(doses)).reshape(len(doses),3)
    total = pooled.sum(axis=0)
    source = read_json(RESULTS/"tgfb_riken_dose_transfer.json.gz")
    require(total.sum(axis=1).tolist() == source["pooled_UMIs"], "Pooled RNA differs from original challenge")
    records, by_dose = {}, {}
    panels = {"all":set(ids),"historical":set(forecasts["historical"]),"remainder":set(forecasts["remainder"])}
    for j,dose in enumerate(doses[1:], 1):
        require(cells[[0,j]].min()>=10,"Insufficient cells in a registered phase")
        names = [g for g,index in ids.items() if pooled[index,[0,j],:].min()>=10]
        observed, composition, fixed = mixture(pooled[[ids[g] for g in names]][:,[0,j],:],total[[0,j]])
        predicted = forecasts["predicted"][str(dose)]
        point = {g:dict(observed=float(obs), gated=predicted[g], composition=float(mix),
                        conditional=predicted[g]+float(mix), standardized=float(std))
                 for g,obs,mix,std in zip(names,observed,composition,fixed,strict=True)}
        records[dose] = point
        by_dose[dose] = {}
        for panel,members in panels.items():
            eligible = [r for g,r in point.items() if g in members]
            by_dose[dose][panel] = dict(genes=len(eligible),
                marginal={m:mean(abs(r["observed"]-r.get(m,0.)) for r in eligible)
                          for m in ("constant","gated","composition","conditional")},
                standardized={m:mean(abs(r["standardized"]-r.get(m,0.)) for r in eligible)
                              for m in ("constant","gated")})
    return dict(phases=list(PHASES), doses=doses, cells=cells.tolist(), phase_UMI=total.tolist(),
                markers=roster, excluded_from_classifier=sorted(excluded), records=records, scores=by_dose,
                source_sha256=SOURCE_HASHES, forecast_sha256=FORECAST_SHA, marker_sha256=sha(MARKERS),
                plan_sha256=sha(RESULTS.parent/"docs/TGFB_RIKEN_PHASE_PLAN.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory",type=Path)
    args = parser.parse_args()
    save(RESULTS/"tgfb_riken_phase_response.json.gz",run(args.source_directory))
