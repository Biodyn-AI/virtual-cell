"""Forecast witnessed mitosis, G2 exit and incomplete observation as distinct outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from daughter_reporter_history import archived_baseline, eligible, neighbor_weights
from daughter_reporter_source import ARMS, SHEETS, SOURCE_SHA, TRAIN_HOURS, decision_rows, paired_cells
from lineage_clock import load, save
from rb_independent_division import digest
from rb_inheritance_transfer import metrics

HORIZONS=(2,4,6,8)
TEST_HOURS=(2,8,14)
LABELS=("event_free_with_followup","mitosis","g2_exit","unresolved")
METHODS=("age","level","velocity","paired","paired_velocity","lagged_phase_velocity")


def outcomes(hour,division,exit_time,cdk):
    if division is not None and exit_time is not None:
        raise ValueError("Source gives both fates for a single cycle")
    witnessed=division if division is not None else exit_time
    if witnessed is not None and witnessed<=hour:
        raise ValueError("Already experienced event")
    codes=[]
    for horizon in HORIZONS:
        end=hour+horizon
        if witnessed is not None and witnessed<=end:
            codes.append(1 if division is not None else 2)
        elif witnessed is not None or (np.isfinite(cdk[5*(12+end)]) and cdk[5*(12+end)]>0):
            codes.append(0)
        else:
            codes.append(3)
    return codes


def prepare(workbook,clocks):
    from openpyxl import load_workbook
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Unexpected original workbook")
    groups={}
    book=load_workbook(workbook,read_only=True,data_only=True)
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            group=[]
            for ident,birth,division,exit_time,cdk,apc in paired_cells(book,sheet):
                for row in decision_rows(arm,ident,birth,division,cdk,apc,clocks):
                    if exit_time is not None and exit_time<=row["hour"]:continue
                    row["fates"]=outcomes(row["hour"],division,exit_time,cdk)
                    group.append(row)
            groups[arm]=group
    finally:
        book.close()
    return groups


def joint(donor,target,method):
    index,w,weights=neighbor_weights(donor,target,method,True)
    codes=np.array([r["fates"] for r in donor])
    # Use identical donor weights for each horizon and each fate. The resulting
    # cumulative incidences inherit the nesting of each donor's event history.
    pred=np.empty((len(target),len(HORIZONS),len(LABELS)))
    for j in range(len(HORIZONS)):
        for code in range(len(LABELS)):
            event=codes[:,j]==code
            prior=np.average(event,weights=weights)
            pred[:,j,code]=(np.sum(w*event[index],axis=1)+2*prior)/(w.sum(1)+2)
    return pred


def freeze(workbook):
    groups=prepare(workbook,TRAIN_HOURS)
    return {"source_sha256":SOURCE_SHA,"donors":{k:eligible(v,True) for k,v in groups.items()}}


def evaluate(group,prob,times):
    observed=np.array([r["fates"] for r in group])
    hour=np.array([r["hour"] for r in group])
    output={}
    for j,horizon in enumerate(HORIZONS):
        strata={}
        for clock in times:
            keep=hour==clock
            y=observed[keep,j]
            p=prob[keep,j]
            target=np.eye(len(LABELS))[y]
            resolved=y!=3
            # Conditional-on-resolved is a different outcome distribution.
            # Renormalize predicted observable outcomes for this sensitivity.
            conditional=p[resolved,1]/np.maximum(1.-p[resolved,3],1e-12)
            strata[str(clock)]={"n":len(y),"counts":np.bincount(y,minlength=4).tolist(),
                                "predicted":p.mean(0).tolist(),"multiclass_brier":float(np.mean(((p-target)**2).sum(1))),
                                "mitosis":metrics(y==1,p[:,1]),"g2_exit":metrics(y==2,p[:,2]),
                                "unresolved":metrics(y==3,p[:,3]),"resolved_mitosis":metrics(y[resolved]==1,conditional)}
        output[str(horizon)]={"clocks":strata,"mean":{metric:float(np.mean([v[metric]["brier"] for v in strata.values()]))
                              for metric in ("mitosis","g2_exit","unresolved","resolved_mitosis")}}
        output[str(horizon)]["mean"]["multiclass_brier"]=float(np.mean([v["multiclass_brier"] for v in strata.values()]))
    return output


def score(workbook,model,previous):
    receivers=prepare(workbook,TEST_HOURS)
    scored={}
    for arm,all_rows in receivers.items():
        donor=[r for name,rows in model["donors"].items() if arm!=name for r in rows]
        rows=eligible(all_rows,True)
        preds={method:joint(donor,rows,method) for method in METHODS}
        tables={method:evaluate(rows,p,TEST_HOURS) for method,p in preds.items()}
        y=np.array([r["fates"][2]==1 for r in rows])
        clock=np.array([r["hour"] for r in rows])
        old=archived_baseline(rows,previous,arm)
        scored[arm]={"eligible":len(all_rows),"included":len(rows),"cells":len({r["id"] for r in rows}),
                     "methods":tables,"deployed_mitosis_6h":float(np.mean([metrics(y[clock==h],old[clock==h])["brier"] for h in TEST_HOURS]))}
    return scored


def forecast(model,arm,hour,age,cdk2,prior_cdk2,apc=None,prior_apc=None,*,hazard_fits=None,apc_delay=0.,estimator=None):
    if arm not in ARMS or not np.isfinite(hour) or not 0<=hour<=18 or not np.isfinite(age) or not 6<=age<=30 or not -12<=hour-age<=0:
        raise ValueError("Expected a study arm, 0–18 h from treatment and daughter aged 6–30 h with a witnessed pretreatment birth")
    if not all(np.isfinite(v) and v>0 for v in (cdk2,prior_cdk2)):
        raise ValueError("DHB ratios must be positive and finite")
    if (apc is None)!=(prior_apc is None) or (apc is not None and not all(np.isfinite(v) and 0<=v<=1 for v in (apc,prior_apc))):
        raise ValueError("Supply both APC/C values in the source activity scale [0,1], or omit both")
    if apc_delay not in (0.,1.2) or (apc_delay and apc is None):
        raise ValueError("The validated APC/C delay is 1.2 hours and requires both APC/C measurements")
    method="velocity" if apc is None else "paired_velocity"
    row=dict(age=age,hour=hour,active=arm!="DMSO",cdk2=cdk2,prior_cdk2=prior_cdk2,apc=apc,prior_apc=prior_apc)
    if apc_delay:
        method="lagged_phase_velocity"
        row.update(lag_apc=apc,lag_prior_apc=prior_apc)
    estimator=estimator or ("neighbors" if hazard_fits is None else "blend")
    if estimator not in ("neighbors","hazard","projected","blend") or (estimator!="neighbors" and hazard_fits is None):
        raise ValueError("The selected estimator requires matching frozen fits")
    if estimator in ("neighbors","blend"):
        donor=[r for name,rows in model["donors"].items() if arm!=name for r in rows]
        values=joint(donor,[row],method)[0]
    if estimator!="neighbors":
        from daughter_competing_hazards import predict
        from daughter_ordered_forecast import ordered
        direct,cumulative=predict([row],method,hazard_fits[arm][method])
        if estimator=="hazard":
            values=cumulative[0]
        else:
            projected=ordered(direct)[0]
            values=projected if estimator=="projected" else .5*(values+projected)
        method=estimator+"_"+method
    return {"method":method,"horizons":{str(h):dict(zip(LABELS,map(float,v))) for h,v in zip(HORIZONS,values)}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="stage",required=True)
    for name,args in (("freeze",("workbook","output")),("score",("workbook","model","previous","output"))):
        cmd=sub.add_parser(name)
        for key in args:cmd.add_argument(key,type=Path)
        if name=="score":cmd.add_argument("--sha256",required=True)
    cmd=sub.add_parser("predict");cmd.add_argument("model",type=Path);cmd.add_argument("--arm",choices=ARMS,required=True)
    cmd.add_argument("--estimator",choices=("blend","neighbors","hazard","projected"),default="blend")
    cmd.add_argument("--hazard-model",type=Path,help="Alternate fitted coefficients; default: the frozen fits stored beside the donor file")
    cmd.add_argument("--apc-delay-hours",type=float,choices=(0.,1.2),default=0.,help="Delay at the end of both supplied APC/C measurement windows")
    for key in ("hour","age","cdk2","prior-cdk2","apc","prior-apc"):
        cmd.add_argument("--"+key,type=float,required=key not in ("apc","prior-apc"))
    a=cli.parse_args()
    if a.stage=="predict":
        try:
            fitted=None
            if a.estimator!="neighbors":
                fitted=load(a.hazard_model or a.model.with_name("daughter_competing_hazards_frozen.json.gz"))
                if fitted["donor_sha256"]!=digest(a.model):cli.error("Training donors differ")
            prediction=forecast(load(a.model),a.arm,a.hour,a.age,a.cdk2,a.prior_cdk2,a.apc,a.prior_apc,
                                hazard_fits=fitted["fits"] if fitted else None,apc_delay=a.apc_delay_hours,estimator=a.estimator)
        except (ValueError,OSError) as exc:
            cli.error(str(exc))
        print(json.dumps(prediction,indent=2))
    elif a.stage=="freeze":
        save(a.output,freeze(a.workbook))
    else:
        if digest(a.model)!=a.sha256:cli.error("Incorrect donor freeze")
        save(a.output,{"arms":score(a.workbook,load(a.model),load(a.previous)),"donor_sha256":a.sha256,"source_sha256":SOURCE_SHA})
