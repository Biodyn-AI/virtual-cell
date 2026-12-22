"""Fit fixed dose-aware production variants and seal the Houston and lab-omission predictions."""
import argparse
import math
from pathlib import Path
from statistics import median

from forecast_riken_tgfb_doses import dose_gates
from forecast_tgfb_lab_consensus import rna_fold
from forecast_tgfb_smad_rna import smad_signals
from score_flat90_transfer import RESULTS,read_json,require,save,sha

SNAPSHOTS={
 "tgfb_lab_consensus_fit":"721cd7893bd426c6f5cb6304842211e426f1c706c67c67e2ee9fd82beee9a5e2",
 "tgfb_lab_consensus_independent":"17aeef214773899cebc1ef00faa14aacae6109ca9c3f7dcf7eff36b78f02c59c",
 "tgfb_grenoble_array_transfer":"2dd5bc2caef4ddc5208f5d2432985d260726f1ccc3899dbfd737aef663714354",
 "tgfb_riken_dose_transfer":"ff33dbfb2647643fde0dbc6ff956b67d09178ca26d54837ee863b9bf0fa054f9",
 "tgfb_berkeley_eight_day_transfer":"2e48251d109d427db940b207d4b0a37cd89e29449b4aaf6cded609fe7f6cc81e"}
DAYS={"Florida":6,"Grenoble":3,"RIKEN":14,"Berkeley":8}
VARIANTS={"parent":(False,2),"historical_no_zeros":(False,0),"augmented_two_zeros":(True,2),"augmented_no_zeros":(True,0)}


def donor_log(observed,day,half,gate):
    require(0<gate<=1 and min(day,half)>0 and math.isfinite(observed),"Unphysical dose or turnover")
    attained=-math.expm1(-math.log(2)*day*1440/half)
    multiplier=1+math.expm1(math.log(2)*observed)/(attained*gate)
    return math.log2(max(.05,min(4.,multiplier)))


def birth_gain(actual,zeros):
    require(zeros in (0,2),"Unexpected shrinkage")
    return 2**median([*actual,*([0.]*zeros)])-1 if len(actual)>=3 else 0.


def observations():
    def snapshot(name):
        path=RESULTS/(name+".json.gz")
        require(sha(path)==SNAPSHOTS[name],"Changed donor source "+name)
        return read_json(path)
    fit=snapshot("tgfb_lab_consensus_fit")
    florida=snapshot("tgfb_lab_consensus_independent")["studies"]["Florida"]["6"]["records"]
    grenoble=snapshot("tgfb_grenoble_array_transfer")["primary"]["records"]
    riken=snapshot("tgfb_riken_dose_transfer")["records"]["CPM"]["vehicle"]
    berkeley=snapshot("tgfb_berkeley_eight_day_transfer")["primary"]["values"]
    points={"Florida":{200:{g:v["observed"] for g,v in florida.items()}},
            "Grenoble":{160:{g:v["observed"] for g,v in grenoble.items()}},
            "RIKEN":{d:{g:v["observed"] for g,v in riken[f"0_to_{d}"].items()} for d in (200,400,800)},
            "Berkeley":{16:berkeley}}
    return fit,points


def forecast(omex,plan):
    fit,raw=observations()
    doses=(0,16,80,160,200,400,800)
    fine=dose_gates(smad_signals(omex,.5,doses),.5)
    coarse=dose_gates(smad_signals(omex,1.,doses),1.)
    require(max(abs(fine[d]-coarse[d]) for d in doses)<.001 and abs(fine[16]-.5492398351555339)<1e-8
            and all(fine[d]==1. for d in (200,400,800)),"Inconsistent registered receptor model")
    require(len(fit["gains"])==89 and len(fit["remainder"])==24 and len(fit["donor_days"])==9
            and all(min(days)>=2 for days in fit["donor_days"].values()),"Changed donor roster")
    alternatives={}
    for grenoble_dose in (160,80):
        points={**raw,"Grenoble":{grenoble_dose:raw["Grenoble"][160]}}
        donors={};folds={};future={}
        for g,existing in fit["per_lab_log_multiplier"].items():
            half=fit["half_minutes"][g]
            additions={lab:median(values) for lab,cohort in points.items()
                       if (values:=[donor_log(measured[g],DAYS[lab],half,fine[d]) for d,measured in cohort.items() if g in measured])}
            donors[g]=additions
            for held in (*DAYS,"Houston"):
                other=[v for lab,v in additions.items() if lab!=held]
                for name,(augment,zeros) in VARIANTS.items():
                    gain=birth_gain([*existing.values(),*(other if augment else [])],zeros)
                    if name=="parent":
                        require(abs(gain-fit["gains"][g])<1e-13,"Original nine-study parent failed replay")
                    if held=="Houston":
                        for day in (1,2,3):
                            future.setdefault(day,{}).setdefault(g,{})[name]=rna_fold(gain,day*1440,half)
                    else:
                        for d in points[held]:
                            folds.setdefault(held,{}).setdefault(d,{}).setdefault(g,{})[name]=rna_fold(gain*fine[d],DAYS[held]*1440,half)
        alternatives[grenoble_dose]=dict(folds=folds,Houston=future,new_donor_log_multipliers=donors)
    return dict(variants=list(VARIANTS),gates=fine,coarse_gates=coarse,by_Grenoble_pM=alternatives,
                original_remainder=fit["remainder"],historical_donor_counts={g:len(v) for g,v in fit["per_lab_log_multiplier"].items()},
                source_sha256=SNAPSHOTS,plan_sha256=sha(plan),code_sha256=sha(Path(__file__)),omex_sha256=sha(omex))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("omex","plan","output"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    save(args.output,forecast(args.omex,args.plan))
    print(sha(args.output))
