"""Evaluate precomputed RNA predictions on Bohn's 2020 quiescent MCF10A cultures."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from forecast_bohn_smad_state import OUT
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def panel_scores(observed, predicted, genes):
    selected = sorted(set(genes) & set(observed))
    require(selected, "No measurable genes in registered panel")
    matched = np.array([observed[g] for g in selected])
    forecast = np.array([predicted[g] for g in selected])
    require(matched.shape == (len(selected),2), "Expected two matched culture pairs")
    center = matched.mean(axis=1)
    errors = np.abs(center-forecast)
    gains = np.abs(center)-errors
    return dict(genes=len(selected), mean_absolute_log2_error=errors.mean(), constant_mae=np.abs(center).mean(),
                individual_repeat_mae=np.abs(matched-forecast[:,None]).mean(axis=0).tolist(),
                gain_over_005=[g for g,v in zip(selected,gains) if v > .05])


def columns(path, roster, names, *, optional_field=None):
    ids = {r["id"]:g for g,r in roster.items()}
    output = {}
    with gzip.open(path, "rt") as stream:
        rows = csv.DictReader(stream)
        require(set(names) <= set(rows.fieldnames), "Unexpected quiescent RNA library headers")
        for row in rows:
            gene = ids.get(row["gene_id"].split(".")[0])
            if gene:
                require(gene not in output and (not row.get("gene_name") or row["gene_name"] == gene),
                        "Duplicate or mismatched RNA identity " + gene)
                output[gene] = np.array([np.nan if n == optional_field and row[n] == "NA" else float(row[n])
                                         for n in names])
    return output


def score(directory):
    require(sha(OUT) == "dedd8dc32ce3cd58717d4271ee4b54e680cb727d488a239d874c7aa234343003", "Wrong sealed forecasts")
    forecast = read_json(OUT)
    roster = forecast["roster"]
    control_path = directory/"GSE223670_rpkms_quiescent_ctrl.csv.gz"
    treatment_path = directory/"GSE223670_rpkms_quiescent_TGFB.csv.gz"
    paths = [control_path,treatment_path]
    controls = columns(control_path,roster,[f"quiescent_ctrl_R{r}_2020" for r in (1,2)])
    panels = dict(original_89=set(roster)-{"MYC"}, historical_16=forecast["historical"], MYC=["MYC"])
    scored = {}
    for ix,h in enumerate((3,6)):
        require(forecast["expression_clocks"][ix] == 60*h, "Unexpected receiving clock")
        treated = columns(treatment_path,roster,[f"quiescent_{h}h_TGFB_R{r}_2020" for r in (1,2)])
        count_path = directory/f"GSE223670_DEseq_quiescent_{h}h_TGFB_vs_quiescent_ctrl.csv.gz"
        counts_table = columns(count_path,roster,[f"Starv_{h}h_TGFb_R{r}" for r in (1,2)] +
                                               [f"Starv_Control_R{r}" for r in (1,2)])
        paths.append(count_path)
        # The specimen columns in the DESeq tables reproduce the separate RPKMs
        # up to a sample-wide normalization factor. Only the coefficient and baseMean
        # are count-based quantities in this deposit.
        embedded = np.array(list(counts_table.values()))
        separate = np.array([np.r_[treated[g],controls[g]] for g in counts_table])
        factors = [np.median(a[b>0]/b[b>0]) for a,b in zip(embedded.T,separate.T)]
        require(np.allclose(embedded,separate*factors,rtol=1e-10,atol=1e-12),
                "Specimen columns are not proportional to separate RPKM measurements")
        measured = {g:np.log2((y+.1)/(controls[g]+.1)).tolist() for g,y in treated.items()
                    if g in controls and min(controls[g]) >= 1.}
        predictors = {"constant":dict.fromkeys(roster,0.)}
        for state,by_lag in forecast["predictions"].items():
            for lag,gene_values in by_lag.items():
                predictors[state+"_"+lag] = {g:v[ix] for g,v in gene_values.items()}
        scores = {p:{k:panel_scores(measured,v,group) for k,v in predictors.items()} for p,group in panels.items()}
        coef = f"log2 fold change (MLE): group Starv Control vs Starv {h}h TGFb"
        fitted = columns(count_path, roster, ["mean of normalized counts for all samples",coef], optional_field=coef)
        observed_fit = {g:-v[1] for g,v in fitted.items() if g in measured and v[0]>=10. and np.isfinite(v[1])}
        sensitivity = {}
        for panel,genes in panels.items():
            selected = set(genes) & set(observed_fit)
            sensitivity[panel] = {name:np.mean([abs(curve[g]-observed_fit[g]) for g in selected])
                                  for name,curve in predictors.items()}
        scored[h] = dict(RPKM=dict(observed_log2=measured, scores=scores),
                         DESeq_coefficient=dict(observed_treated_vs_control_log2=observed_fit,
                                                mean_absolute_log2_errors=sensitivity,
                                                verified_specimen_RPKM_rows=len(counts_table), RPKM_scales=factors))
    return dict(forecast_sha256=sha(OUT), curves=scored, sources={p.name:sha(p) for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna_directory", type=Path)
    save(RESULTS/"bohn_quiescent_rna_independent_score.json.gz", score(parser.parse_args().rna_directory))
