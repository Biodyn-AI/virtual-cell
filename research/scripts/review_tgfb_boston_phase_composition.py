"""Assess the role of cell-cycle composition in late Boston RNA using independent marker genes."""
import argparse
from pathlib import Path
from xml.etree import ElementTree
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from review_osm_single_cell_phase import standardized
from review_tgfb_boston_author_qc import geo_barcode, worksheet_rows
from score_benary_phase_balance import MARKERS, PHASES, classify
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_six_day_single_cell import ARRAY, DAYS, FORECAST
from score_tgfb_transcription_occupancy import summarize_panel


def phase_contrasts(counts, totals, weights):
    pooled = counts.sum(axis=2) / totals.sum(axis=1)
    within = counts / totals
    return np.log2(pooled[:, 1] / pooled[:, 0]), standardized(counts, totals, weights), np.log2(within[:,1] / within[:,0])


def review(path):
    qc = read_json(RESULTS / "tgfb_six_day_boston_author_qc.json.gz")
    require(sha(path) == qc["source_sha256"], "Changed curated expression matrix")
    predictions = read_json(FORECAST)
    reads = read_json(RESULTS / "tgfb_six_day_single_cell_transfer.json.gz")
    array = read_json(ARRAY)["cohorts"]["Boston"]
    historical = read_json(RESULTS / "tgfb_sustained_rna_forecasts.json.gz")["historical"]
    by_symbol = {s:g for g,s in reads["physical_symbols"].items()}
    counts, symbols = [], []
    with zipfile.ZipFile(path) as packed:
        strings = ["".join(r.itertext()) for r in ElementTree.fromstring(packed.read("xl/sharedStrings.xml"))]
        rows = worksheet_rows(packed)
        labels = [strings[int(x)] for x in next(rows)]
        mapped = [(i, geo_barcode(s)) for i,s in enumerate(labels[1:],1)]
        keep = [i for i,x in mapped if x is not None]
        day_index = np.array([DAYS.index(x[1]) for _,x in mapped if x is not None])
        for row in rows:
            symbols.append(strings[int(row[0])])
            counts.append(np.asarray([row[j] for j in keep], dtype="int32"))
    matrix = sparse.csr_matrix(np.vstack(counts))
    index = pd.Index(symbols)
    unique = ~index.duplicated(keep=False)
    markers = pd.read_csv(MARKERS,sep="\t").groupby("phase").gene.agg(list).to_dict()
    excluded = set(by_symbol) | set(by_symbol.values())
    calls, roster = classify(matrix[np.flatnonzero(unique)], index[unique], markers, excluded)
    group = 3*day_index + calls
    incidence = sparse.csr_matrix((np.ones(len(calls),dtype=int), (np.arange(len(calls)), group)), shape=(len(calls),12))
    pseudobulk = (matrix @ incidence).toarray().reshape(len(index),4,3)
    cells = np.bincount(group,minlength=12).reshape(4,3)
    require(pseudobulk.sum(axis=(0,2)).tolist() == [qc["samples"][str(d)]["total_UMI"] for d in DAYS], "Author pseudobulk mismatch")
    ix = {g:index.get_loc(s) for s,g in by_symbol.items() if s in index and unique[index.get_loc(s)]}
    output = {}
    for j, day in enumerate(DAYS[1:],1):
        phases = np.flatnonzero(np.min(cells[[0,j]],axis=0) >= 10)
        require(len(phases)>0, "No phases present in both observed samples")
        counts = pseudobulk[:,[0,j],:][:,:,phases]
        selected = {g:i for g,i in ix.items() if counts[i].min() >= 10}
        names = list(selected)
        weights = cells[0,phases] / cells[0,phases].sum()
        marginal, balanced, within = phase_contrasts(counts[list(selected.values())], counts.sum(axis=0), weights)
        expected = qc["outcomes"][str(day)]["whole_library"]["records"]
        records = {}
        for mode, values in (("matched_marginal",marginal),("phase_standardized",balanced)):
            physical = {g:dict(paired_log2=[obs],prediction=expected[g]["prediction"]) for g,obs in zip(names,values,strict=True)}
            panels = dict(all=sorted(set(names)-{"MYC"}), historical=sorted(set(names)&set(historical)), MYC=["MYC"])
            common = sorted((set(names)&set(array[str(day)]["records"]))-{"MYC"})
            target = [array[str(day)]["records"][g]["paired_log2"][0] for g in common]
            obs = [physical[g]["paired_log2"][0] for g in common]
            records[mode] = dict(panels={k:summarize_panel(physical,v,"native_weighted") for k,v in panels.items()},
                                 observations={g:y["paired_log2"][0] for g,y in physical.items()},
                                 array_common=len(common),array_spearman=float(spearmanr(target,obs).statistic))
        output[day] = dict(phase_labels=[PHASES[i] for i in phases],reference_weights=weights.tolist(),
                           within_by_gene={g:within[n].tolist() for n,g in enumerate(names)}, methods=records)
    return dict(days=output, called_phases={d:dict(zip(PHASES,cells[j].tolist())) for j,d in enumerate(DAYS)},
                markers=roster, excluded=sorted(excluded), source_sha256=qc["source_sha256"], marker_sha256=sha(MARKERS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workbook",type=Path)
    save(RESULTS / "tgfb_six_day_boston_phase_composition.json.gz", review(cli.parse_args().workbook))
