"""Evaluate the sealed RNA production ablation with one vote per omitted laboratory."""
import argparse
from pathlib import Path
from statistics import mean

from forecast_tgfb_rna_amplitude import DAYS,VARIANTS,observations
from score_flat90_transfer import read_json,require,save,sha

SEAL="8030e79bc753c304f8127348cb068aec043b7df906c2ac27c2603023417f96c4"


def summarize_genes(studies,members):
    summary={}
    for g in members:
        gains={lab:point[g]["gain"] for lab,point in studies.items() if g in point}
        summary[g]=dict(eligible=len(gains),wins=[lab for lab,v in gains.items() if v>.05],
                        losses=[lab for lab,v in gains.items() if v<-.05],
                        equal_study_gain=mean(gains.values()) if gains else None)
    return dict(by_gene=summary,replicated=sorted(g for g,v in summary.items() if len(v["wins"])>=2))


def score(frozen):
    require(sha(frozen)==SEAL,"Changed preregistered numerical forecasts")
    registered=read_json(frozen)
    fit,source=observations()
    alternatives={}
    for level,experiments in registered["by_Grenoble_pM"].items():
        points={**source,"Grenoble":{int(level):source["Grenoble"][160]}}
        study_records={v:{} for v in VARIANTS}
        for lab,conditions in points.items():
            require(set(map(int,experiments["folds"][lab]))==conditions.keys(),"Missing forecast condition")
            # High-dose RIKEN measurements share a control, and yield one mean error/vote.
            genes=sorted(set.intersection(*(set(v) for v in conditions.values()))&set(fit["gains"]))
            require(all(set(rows).intersection(fit["gains"])==set(genes) for rows in conditions.values()),"Unexpected varying eligibility")
            for name in VARIANTS:
                rows={}
                for gene in genes:
                    obs=[v[gene] for v in conditions.values()]
                    pred=[experiments["folds"][lab][str(d)][gene][name] for d in conditions]
                    error=mean(abs(y-p) for y,p in zip(obs,pred,strict=True))
                    constant=mean(map(abs,obs))
                    rows[gene]=dict(MAE=error,constant=constant,gain=constant-error,
                        mean_forecast_amplitude=mean(map(abs,pred)),observed=obs,predicted=pred)
                study_records[name][lab]=rows
        panels={}
        for panel,genes in (("broad",fit["gains"]),("remainder",fit["remainder"])):
            comparisons={}
            for variant,studies in study_records.items():
                by_lab={}
                for lab,rows in studies.items():
                    eligible=sorted(set(genes)&rows.keys())
                    by_lab[lab]=dict(n=len(eligible),constant=mean(rows[g]["constant"] for g in eligible),
                        MAE=mean(rows[g]["MAE"] for g in eligible),wins=sum(rows[g]["gain"]>.05 for g in eligible),
                        losses=sum(rows[g]["gain"]<-.05 for g in eligible),
                        measurable_amplitude=sum(rows[g]["mean_forecast_amplitude"]>.05 for g in eligible),
                        nonzero=sum(rows[g]["mean_forecast_amplitude"]>0 for g in eligible))
                summary=summarize_genes(studies,genes)
                comparisons[variant]=dict(studies=by_lab,equal_study_MAE=mean(r["MAE"] for r in by_lab.values()),
                    equal_study_constant=mean(r["constant"] for r in by_lab.values()),**summary)
            previous=set(comparisons["parent"]["replicated"])
            for variant,c in comparisons.items():
                qualified=set(c["replicated"])
                c["versus_parent"]=dict(retained=sorted(previous&qualified),added=sorted(qualified-previous),
                                        lost=sorted(previous-qualified),MAE_difference=c["equal_study_MAE"]-comparisons["parent"]["equal_study_MAE"])
            panels[panel]=comparisons
        alternatives[level]=dict(registered_panels=panels,records=study_records)
    return dict(by_Grenoble_pM=alternatives,forecast_sha256=SEAL,code_sha256=sha(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    save(args.output,score(args.forecast))
    print(sha(args.output))
