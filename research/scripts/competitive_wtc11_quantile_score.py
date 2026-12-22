"""Report the preregistered secondary H1 RNA comparison on the primary WTC-11 observation panels."""
import argparse
from pathlib import Path

from competitive_arc_reference import digest
from competitive_arc_reference_pds import compare_ranks
from competitive_crispri import dump,load


def score(primary,forecast_seal,output):
    benchmark=load(primary);seal=load(forecast_seal)
    if benchmark["conditional_sha256"]!=seal["forecast_sha256"] or benchmark["frozen"]["forecasts"]!=seal["primary_forecasts_sha256"]:
        raise ValueError("The WTC evaluation used a different frozen primary or secondary forecast")
    reports={}
    for key in ("h1_depth","wtc_depth"):
        methods=benchmark["reports"][key]["scores"]
        conditional=methods["conditional"];names=sorted(conditional["errors"])
        if not set(names).issubset(seal["targets"]):raise ValueError("Unexpected WTC response target")
        comparisons={}
        for ref in ("unchanged","liu"):
            comparisons[ref]=dict(
                mae_reduction=compare_ranks(methods[ref]["errors"],conditional["errors"]),
                pds_gain=compare_ranks(conditional["per_target"],methods[ref]["per_target"]))
        reports[key]=dict(targets=names,depth=benchmark["observation"]["scales"][key],paired=comparisons,
                          summary={m:{metric:methods[m][metric] for metric in ("mae","mean_pds","top1","mean_correlation")}
                                   for m in ("conditional","liu","unchanged","joint")})
    dump(output,dict(secondary=True,primary_depth="h1_depth",primary_metric="targetwise downstream MAE",
                     reports=reports,shared_readouts=benchmark["observation"]["readouts"],bootstrap_draws=10000,
                     test_panel_is_fixed=True,observation_sha256=benchmark["observation"]["observed_sha256"],
                     canonical_scores_sha256=digest(primary),forecast_sha256=seal["forecast_sha256"]))
    print({k:v["summary"] for k,v in reports.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("primary","forecast_seal","output"):p.add_argument(k,type=Path)
    score(**vars(p.parse_args()))
