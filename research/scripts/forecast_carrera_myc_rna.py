"""Freeze and score the upstream MYC RNA response to EGF in the complete Carrera series."""
import argparse
import gzip
import json
from math import log2
from pathlib import Path

from quantify_gupta_full_libraries import checksum
from score_gupta_rna_stock import FREEZE as PANEL_FREEZE
from score_gupta_rna_stock import TIMES, aggregate_transcripts, evaluate, guide_contrasts, median_ratio_factors
from zeisel_precursor import ROOT

MYC = "ENSG00000136997"
MODELS = {"parent":"39aa16848bd98ab8c1775fb9492ffba382188f65760bca3ace9d34a820b9d7c7",
          "polymerase":"84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216"}
FORECAST = ROOT/"results/carrera_myc_stock_forecast.json"
SCORE = ROOT/"results/carrera_myc_stock_score.json"


def compare(values, factors, predictions, eligible):
    curves = guide_contrasts(values, factors)
    arms = {name: {"MYC": forecast} for name, forecast in predictions.items()}
    panel = ["MYC"] if eligible else []
    return {label: dict(observed_log2=observed,
                        across_30_90_180=evaluate(arms, {"MYC":observed}, panel, [1,2,3]),
                        at_180=evaluate(arms, {"MYC":observed}, panel, [3]))
            for label, observed in curves.items()}


def freeze(parent, polymerase):
    from fit_erk_rna_response import forecast

    predictions = {"constant":[0.]*4}
    precision = {}
    backgrounds = {"parent":"flat90_nuclear_proxy_parent.json.gz","polymerase":"pol2_transient_carrera.json.gz"}
    for name, path in [("parent",parent), ("polymerase",polymerase)]:
        with gzip.open(ROOT/"results"/backgrounds[name]) as stream:
            panel = json.load(stream)
        if panel["sbml_sha256"] != MODELS[name] or "MYC" in panel["genes"] or panel["minutes"] != TIMES:
            raise ValueError("Expected the registered background and an additional upstream target")
        if checksum(path) != MODELS[name]:
            raise ValueError("Unexpected whole-cell model: "+name)
        run = forecast(path.read_text(), ["MYC"], "E-MTAB-9881", protocol=(48,3.12,TIMES), paired=False)
        predictions[name] = [log2(v) for v in run["models"]["erk_gene_gain"]["MYC"]["rna_fold"]]
        precision[name] = run["all_state_precision"]
    return dict(accession="E-MTAB-9881", gene="MYC", ensembl_gene_id=MYC,
                endpoint="polyadenylated exonic RNA abundance, fraction disputed", minutes=TIMES,
                dose_nM=3.12, withdrawal_h=48, reference="own T0 within guide",
                primary="median-ratio scaled summed TPM, >=10 estimated fragments in every library",
                comparisons=["equal weight across 30, 90, 180 minutes", "180 minutes individually"],
                predictions_log2=predictions, solver_precision=precision, sbml_sha256=MODELS,
                panel_freeze_sha256=checksum(PANEL_FREEZE), runner_sha256=checksum(Path(__file__)))


def score(work):
    registered = json.loads(FORECAST.read_bytes())
    if registered["runner_sha256"] != checksum(Path(__file__)) or registered["panel_freeze_sha256"] != checksum(PANEL_FREEZE):
        raise ValueError("Registered MYC comparison changed")
    counts, tpm, sources = aggregate_transcripts(work, work/"quant")
    methods = {}
    eligibility = min(counts[MYC]) >= 10
    for name, matrix, factors in [("primary",tpm,median_ratio_factors(list(tpm.values()))),
                                  ("estimated_counts",counts,median_ratio_factors(list(counts.values()))),
                                  ("unscaled_TPM",tpm,[1.]*12)]:
        methods[name] = compare(matrix[MYC],factors,registered["predictions_log2"],eligibility)
    return dict(forecast_sha256=checksum(FORECAST), gene=MYC, eligible=eligibility, methods=methods,
                estimated_counts=counts[MYC], tpm=tpm[MYC], sources={r:s["abundance_sha256"] for r,s in sources.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    f = sub.add_parser("freeze")
    f.add_argument("parent",type=Path)
    f.add_argument("polymerase",type=Path)
    s = sub.add_parser("score")
    s.add_argument("work",type=Path)
    args = cli.parse_args()
    output, payload = (FORECAST, freeze(args.parent,args.polymerase)) if args.action=="freeze" else (SCORE,score(args.work))
    serialized = json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if output.exists() and output.read_text()!=serialized:
        raise ValueError("Existing result does not reproduce")
    if not output.exists():
        with output.open("x") as stream:
            stream.write(serialized)
    print(output,checksum(output),flush=True)
