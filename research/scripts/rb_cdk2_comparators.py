"""Compare donor-only empirical forecasts with measured CDK2 across independent MCF10A studies."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from lineage_clock import load, save
from rb_cdk2_cross_lab import receiver_signals
from rb_independent_division import ARMS, CLOCKS, SHEETS, SOURCE_SHA, digest, resolve
from rb_inheritance_transfer import equal_weights, metrics
from rb_lineage_division import coefficients


def kernel(donor, target, reporter, timed=False):
    """Exact product-Gaussian matching of grouped donor observations on the declared grid."""
    def indices(rows):
        age = np.rint((np.array([r["age"] for r in rows])-6)*5).astype(int)
        if np.any((age<0)|(age>120)):
            raise ValueError("Age outside donor landmark support")
        state = np.rint(np.clip([r["cdk2"] for r in rows],0,2.5)*40).astype(int) if reporter else np.zeros(len(rows),int)
        return age,state
    wa = np.exp(-.5*((np.arange(121)[:,None]-np.arange(121))/15)**2)
    states = np.arange(101 if reporter else 1)
    ws = np.exp(-.5*((states[:,None]-states)/6)**2)
    da,ds = indices(donor)
    ta,ts = indices(target)
    w = equal_weights(donor)
    y = np.array([r["y"] for r in donor],float)
    donor_hour = np.array([r["hour"] for r in donor])
    donor_active = np.array([r["active"] for r in donor])
    groups = [(r["hour"],r["active"]) if timed else (None,None) for r in target]
    forecasts = np.empty(len(target))
    for group in sorted(set(groups)):
        h,active = group
        selected = np.ones(len(donor),bool) if h is None else (donor_hour==h)
        if timed and np.any(selected&(donor_active==active)):
            selected &= donor_active==active
        if not selected.any():
            raise ValueError("No donor at the target treatment time")
        shape = (121,len(states))
        count,events = np.zeros(shape),np.zeros(shape)
        np.add.at(count,(da[selected],ds[selected]),w[selected])
        np.add.at(events,(da[selected],ds[selected]),w[selected]*y[selected])
        prior = events.sum()/count.sum()
        # Matrix products are the direct Gaussian sums on the binned covariates.
        table = (wa@events@ws+2*prior)/(wa@count@ws+2)
        picked = np.array([g==group for g in groups])
        forecasts[picked] = table[ta[picked],ts[picked]]
    return forecasts


def ridge_matrix(rows,reporter,timed,both_treatment_classes):
    age = np.array([r["age"] for r in rows],float)
    a = np.column_stack(((age-18)/12,np.maximum(0,age-12)/12,np.maximum(0,age-24)/12))
    s = np.clip([r["cdk2"] for r in rows],0,2.5)
    c = np.column_stack((s,np.maximum(0,s-.5),np.maximum(0,s-1.2)))
    cols = [np.ones(len(rows)),a]
    if reporter:
        cols.extend((c,*[c*col[:,None] for col in a.T]))
    if timed:
        hour = np.array([r["hour"] for r in rows])
        active = np.array([r["active"] for r in rows])
        clock = np.column_stack([hour==h for h in CLOCKS[1:]])
        cols.append(clock)
        if both_treatment_classes:
            cols.extend((active,clock*active[:,None]))
        if reporter:
            cols.extend(c*col[:,None] for col in clock.T)
    return np.column_stack(cols)

def fit_ridge(donor,reporter,timed):
    both_classes=len({r["active"] for r in donor})==2
    x=ridge_matrix(donor,reporter,timed,both_classes)
    return {"coefficients":coefficients(x,np.array([r["y"] for r in donor],float),equal_weights(donor),False),
            "both_treatment_classes":both_classes}


def ridge(donor,target,reporter,timed=False):
    fit=fit_ridge(donor,reporter,timed)
    return expit(ridge_matrix(target,reporter,timed,fit["both_treatment_classes"])@fit["coefficients"])


def prepare(folder,workbook,events):
    from openpyxl import load_workbook
    if digest(workbook)!=SOURCE_SHA or load(events)["source_sha256"]!=SOURCE_SHA:
        raise ValueError("Cornwell source mismatch")
    paths=sorted(folder.glob("cellinfo_*.json.gz"))
    if len(paths)!=8:
        raise ValueError("Missing Min donor field")
    groups={}
    for path in paths:
        groups[path.stem] = [dict(id=f'{r["id"]}@{r["age"]}',age=r["age"],cdk2=r["cdk2"],field=r["field"],
                       hour=0,active=False,y=r["split"],resolved=r["resolved"]) for r in load(path)["rows"] if r["cdk2"] is not None]
    book=load_workbook(workbook,read_only=True,data_only=True)
    try:
        observations=load(events)["observations"]
        for arm,sheet in zip(ARMS,SHEETS):
            rows=observations[arm]
            levels=receiver_signals(book,arm,sheet,rows)
            groups[arm]=[dict(id=f'{r["id"]}@{r["hour"]}',age=r["age"],cdk2=state,field=f'{arm}@{r["hour"]}',
                       hour=r["hour"],active=arm!="DMSO",y=r["event"],resolved=r["resolved"])
                    for r,state in zip(rows,levels) if state is not None]
    finally:
        book.close()
    return {"groups":groups,"source_sha256":{str(p.name):digest(p) for p in [workbook,events,*paths]}}


def forecasts(prepared,results):
    groups=prepared["groups"]
    fields=sorted(set(groups)-set(ARMS))
    min_donor=[r for k in fields for r in groups[k]]
    baselines=load(results/"rb_independent_native_held_frozen.json.gz")["probabilities"]
    outputs={}
    for held,target_with_events in groups.items():
        # Strip outcome and follow-up fields before handing receiver data to any estimator.
        target=[{k:v for k,v in r.items() if k not in ("y","resolved")} for r in target_with_events]
        methods={}
        if held in ARMS:
            datasets={"Min":min_donor,"other_arms":[r for k in ARMS if k!=held for r in groups[k]]}
            if held!="DMSO":
                datasets["vehicle"]=groups["DMSO"]
        else:
            other_wells=[f for f in fields if f.split("_")[1]!=held.split("_")[1]]
            datasets={"vehicle":groups["DMSO"],"other_Min_wells":[r for f in other_wells for r in groups[f]]}
        for name,donor in datasets.items():
            if any(r["field"]==held or r["field"].split("@")[0]==held for r in donor):
                raise ValueError("Held group leaked into donor")
            use_time=held in ARMS and name!="Min"
            for estimator in (kernel,ridge):
                for state in (False,True):
                    label=f'{name}_{estimator.__name__}_'+("CDK2" if state else "age")
                    methods[label]=estimator(donor,target,state,timed=use_time)
        if held in ARMS:
            evidence=logit(np.clip(methods["Min_kernel_CDK2"],1e-8,1-1e-8))-logit(np.clip(methods["Min_kernel_age"],1e-8,1-1e-8))
            for name in ("held_age_time_perturbation","held_RB","held_matched","external_RB","vehicle_RB","vehicle_age_time"):
                if name in baselines[held]:
                    prob=resolve(baselines[held][name],target)
                    methods[name+"_Min_kernel_update"]=expit(logit(np.clip(prob,1e-8,1-1e-8))+evidence)
        outputs[held]={"ids":[r["id"] for r in target],"predictions":{k:v.tolist() for k,v in methods.items()}}
    return {"forecasts":outputs,"source_sha256":prepared["source_sha256"],
            "baseline_sha256":digest(results/"rb_independent_native_held_frozen.json.gz")}


def evaluate(prepared,predicted):
    if prepared["source_sha256"]!=predicted["source_sha256"]:
        raise ValueError("Forecast was trained from different releases")
    scores={}
    for held,rows in prepared["groups"].items():
        frozen=predicted["forecasts"][held]
        if [r["id"] for r in rows]!=frozen["ids"]:
            raise ValueError("Held landmarks differ from frozen order")
        y=np.array([r["y"] for r in rows],bool)
        hour=np.array([r["hour"] for r in rows])
        scores[held]={}
        for group,mask in (("all",np.ones(len(rows),bool)),("resolved",np.array([r["resolved"] for r in rows]))):
            strata={}
            for h in np.unique(hour):
                keep=mask&(hour==h)
                strata[str(h)]={k:metrics(y[keep],np.array(v)[keep]) for k,v in frozen["predictions"].items()}
            means={k:{m:float(np.mean([s[k][m] for s in strata.values() if s[k][m] is not None]))
                      for m in ("brier","auc")} for k in frozen["predictions"]}
            scores[held][group]={"n":int(mask.sum()),"positive":int(y[mask].sum()),"time":strata,"mean":means}
    return scores


def predict_one(release,arm,hour,age,state,method="auto"):
    if arm not in release["arms"] or hour not in CLOCKS or not 6<=age<=30 or not np.isfinite(state) or state<=0:
        raise ValueError("Expected a registered arm, 0/6/12/18 h landmark, age 6-30 h and positive observed CDK2")
    if not -12-1e-9<=hour-age<=1e-9:
        raise ValueError("Source cohort requires a witnessed birth in the 12 h before treatment")
    fit=release["arms"][arm]
    if method=="auto":
        method="kernel" if arm=="DMSO" else "ridge"
    if method=="kernel" and "kernel" in fit:
        return fit["kernel"][str(hour)][int(np.rint((age-6)*5))][int(np.rint(np.clip(state,0,2.5)*40))]
    if method!="ridge":
        raise ValueError("The matched-donor table is exported for DMSO only")
    x=ridge_matrix([dict(age=age,cdk2=state,hour=hour,active=arm!="DMSO")],True,True,fit["ridge"]["both_treatment_classes"])
    return float(expit(x@fit["ridge"]["coefficients"])[0])


def export(prepared,frozen):
    if prepared["source_sha256"]!=frozen["source_sha256"]:
        raise ValueError("Fitted donors and original forecast disagree")
    cohorts=prepared["groups"]
    out={"arms":{},"source_sha256":prepared["source_sha256"]}
    for arm in ARMS:
        names=[k for k in ARMS if k!=arm]
        donor=[r for k in names for r in cohorts[k]]
        fit={"ridge":fit_ridge(donor,True,True),"donor_arms":names}
        out["arms"][arm]=fit
        if arm=="DMSO":
            # Preserve the exact donor kernel at its evaluation grid in four treatment-clock tables.
            fit["kernel"]={}
            for hour in CLOCKS:
                grid=[dict(age=6+i/5,cdk2=j/40,hour=hour,active=False)
                      for i in range(121) for j in range(101)]
                fit["kernel"][str(hour)]=kernel(donor,grid,True,True).reshape(121,101).tolist()
        rows=cohorts[arm]
        expected=frozen["forecasts"][arm]
        if expected["ids"]!=[r["id"] for r in rows]:
            raise ValueError("Held receiver ID mismatch")
        for method in (("ridge","kernel") if arm=="DMSO" else ("ridge",)):
            check=[predict_one(out,arm,r["hour"],r["age"],r["cdk2"],method) for r in rows]
            difference=np.max(np.abs(expected["predictions"]["other_arms_"+method+"_CDK2"]-np.array(check)))
            if difference>1e-12:
                raise ValueError("Exported forecast differs from its held evaluation")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for cmd,args in (("prepare",("source","workbook","events","out")),("freeze",("prepared","results","out")),
                     ("score",("prepared","frozen","out")),("export",("prepared","frozen","out"))):
        spec=sub.add_parser(cmd)
        for arg in args:
            spec.add_argument(arg,type=Path)
    one=sub.add_parser("predict")
    one.add_argument("model",type=Path)
    one.add_argument("--arm",choices=ARMS,required=True)
    one.add_argument("--hour",type=int,choices=CLOCKS,required=True)
    one.add_argument("--age",type=float,required=True)
    one.add_argument("--cdk2",type=float,required=True)
    one.add_argument("--method",choices=("auto","ridge","kernel"),default="auto")
    a=cli.parse_args()
    if a.stage=="predict":
        print(predict_one(load(a.model),a.arm,a.hour,a.age,a.cdk2,a.method))
        raise SystemExit
    if a.stage=="prepare":
        content=prepare(a.source,a.workbook,a.events)
    elif a.stage=="freeze":
        content=forecasts(load(a.prepared),a.results)
    elif a.stage=="export":
        content=export(load(a.prepared),load(a.frozen))
    else:
        content={"held":evaluate(load(a.prepared),load(a.frozen)),"prepared_sha256":digest(a.prepared),"frozen_sha256":digest(a.frozen)}
    save(a.out,content)
