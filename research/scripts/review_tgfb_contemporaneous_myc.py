"""Score the frozen donor-clock MYC predictions and inspect which native RNA gains recur."""
import argparse
from math import log2
from pathlib import Path
from statistics import mean
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SCORED = RESULTS / "tgfb_contemporaneous_native_scored.json.gz"
CLOCK = RESULTS / "lyon_emt_state_forecast.json.gz"


def independent_omissions(total, polysomal):
    ratios=[p/t for p in polysomal if p is not None for t in total if t is not None and t>0]
    return [min(ratios),max(ratios)] if ratios else None


def review():
    require(sha(SCORED)=="881db8cbcdeab229aa4402caa8517b222bf21c72b3771b4d44045526ceaa98f1" and
            sha(CLOCK)=="c79a5e6f74b9510018170e118715c64ed5d767c42ab73b2b838a9b0991804a02","Changed sealed outcomes or forecast")
    native,clock=read_json(SCORED),read_json(CLOCK)
    fractions=native["day3"]["all_fraction_signals"]["MYC"]
    results={}
    for day,study in ((2,"GSE145850_day2"),(3,"GSE81955_day3")):
        primary=native["primary"][study]["genes"]["MYC"]
        clock_pred=clock["clock_predictions"]["MYC"][day-1]
        observed=primary["observed_log2"]
        possible=(primary["culture_log2"] if day==2 else [log2(v) for v in fractions["total"]["omit_one_per_arm_folds"]])
        alternatives={"native_weighted":primary["prediction"]["native_weighted"],"native_full":primary["prediction"]["native_full"],
                      "donor_clock":clock_pred,"constant":0}
        results[study]=dict(measured_log2=observed,measured_fold=2**observed,forecasts=alternatives,
                            log2_errors={m:abs(y-observed) for m,y in alternatives.items()},
                            gain_over_native_weighted=abs(primary["prediction"]["native_weighted"]-observed)-abs(clock_pred-observed),
                            donor_clock_gain_over_constant_under_culture_sensitivity=[abs(y)-abs(y-clock_pred) for y in possible])
    secondary={}
    common=set(native["common_panel"])
    expanded=set(native["sensitivity_day2"]["CPM"]["groups"]["panel"]["genes"]) & set(native["primary"]["GSE81955_day3"]["groups"]["panel"]["genes"])
    for name in ("native_full","native_weighted"):
        a=native["primary"]["GSE145850_day2"]["genes"]
        b=native["primary"]["GSE81955_day3"]["genes"]
        c=native["sensitivity_day2"]["CPM"]["genes"]
        d=native["sensitivity_day2"]["median_ratio"]["genes"]
        def gain(row):
            return row["error"]["constant"]-row["error"][name]
        robust, expanded_robust = [], []
        for g in sorted(expanded):
            variants=c[g]["culture_log2"]+d[g]["culture_log2"]
            folds=native["day3"]["all_fraction_signals"][g]["total"]["omit_one_per_arm_folds"]
            p2,p3=c[g]["prediction"][name],b[g]["prediction"][name]
            if all(v is not None and v>0 for v in folds) and all(abs(y)-abs(y-p2)>.05 for y in variants) and all(
                abs(log2(v))-abs(log2(v)-p3)>.05 for v in folds):
                expanded_robust.append(g)
                if g in common and all(abs(y)-abs(y-p2)>.05 for y in a[g]["culture_log2"]):
                    robust.append(g)
        secondary[name]=dict(same_18_gene_MAE={
            method:{m:mean(dataset[g]["error"][m] for g in common if g in dataset) for m in ("constant",name)} for
            method,dataset in (("day2_author",a),("day2_CPM",c),("day2_median_ratio",d),("day3_author",b))},
            expanded_common=len(expanded),expanded_gain_on_both_normalizations_and_day3=sorted(
                g for g in expanded if g in d and min(gain(c[g]),gain(d[g]),gain(b[g]))>.05),
            expanded_gain_on_each_culture_and_normalization=expanded_robust,
            all_available_primary_culture_and_normalization_gains_above_005=robust)
    return dict(native_observation_sha256=sha(SCORED),clock_sha256=sha(CLOCK),MYC=results,
                independent_fraction_omission_range=independent_omissions(fractions["total"]["omit_one_per_arm_folds"],
                    fractions["polysomal"]["omit_one_per_arm_folds"]),secondary_common_genes=secondary,
                clock_plan_sha256=sha(RESULTS.parent/"docs/TGFB_CONTEMPORANEOUS_MYC_CLOCK_PLAN.md"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=RESULTS/"tgfb_contemporaneous_myc_clock.json.gz")
    save(cli.parse_args().output,review())
