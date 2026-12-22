"""Audit terminal-frame exit annotations and forecast the deposited endpoint."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit

from cdk2_exit_benchmark import boot,design,intervals,measure,prevalence
from cdk2_exit_source import ARMS,SHEETS,SOURCE_SHA,TRAIN_HOURS,paired_cells,rolling,timed_rows
from lineage_clock import load,save
from phase_exit_landmark import FRESH,phase_ages
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights
from rb_lineage_division import coefficients

ORIGINS=(2.6,8.6,14.6)
LABELS=("any","preterminal","terminal","early_resolved")
MODES=("clock","level","two_windows","cdk_phase","both_phase")


def first_drop(smoothed,first,length,require_high):
    high=False;low_run=0
    for i in range(first,len(smoothed)):
        value=smoothed[i]
        if np.isfinite(value) and value>.7:
            high=True
        if i<60:continue
        if np.isfinite(value) and value<=.6 and (high or not require_high):
            low_run+=1
            if low_run==length:return (i-length+1-60)/5
        else:low_run=0
    return None


def summarize(records):
    out={}
    for key,rs in records.items():
        end=[r["end"] for r in rs if r["end"] is not None]
        final=[r["final_dhb"] for r in rs if r["final_dhb"] is not None]
        methods={}
        for method in ("cross5","cross3","low5"):
            observed=[r for r in rs if r[method] is not None]
            delta=[r[method]-r["exit_time"] for r in observed if r["exit_time"] is not None]
            methods[method]=dict(detected=len(observed),median_crossing=float(np.median([r[method] for r in observed])) if observed else None,
                      median_signed_offset=float(np.median(delta)) if delta else None,within_2h=sum(abs(x)<=2 for x in delta),
                      at_least_4h_earlier=sum(x<=-4 for x in delta))
        out[key]=dict(cells=len(rs),visible_in_last_frame=len(final),late_median_DHB=float(np.median(final)) if final else None,
                      median_last_observed_hour=float(np.median(end)) if end else None,methods=methods)
    return out


def current_rows(arm,ident,birth,mit,ex,cdk,classification,clocks,smoothed=None):
    """Enroll a visible, event-free daughter using only past and current DHB."""
    if not -12<=birth<=0:
        return []
    if smoothed is None:
        smoothed=rolling(cdk,round((12+birth)*5))
    rows=[]
    for hour in clocks:
        age=round(hour-birth,1)
        frame=round((12+hour)*5)
        if not 6<=age<=30 or any(event is not None and event<=hour for event in (mit,ex)):
            continue
        if not np.isfinite(cdk[frame]) or cdk[frame]<=0 or not np.isfinite(smoothed[frame]):
            continue
        rows.append(dict(id=ident,arm=arm,field=f"{arm}@{hour}",hour=hour,age=age,active=arm!="DMSO",
                         cdk2=float(smoothed[frame]),exit=classification in ("terminal","preterminal")))
    return rows


def prepare(workbook):
    if digest(workbook)!=SOURCE_SHA:raise ValueError("Wrong original ED3 workbook")
    book=load_workbook(workbook,read_only=True,data_only=True);groups={};current={};audit={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            metadata=defaultdict(list);rows=[];current[arm]=[]
            for ident,birth,mit,ex,cdk,apc in paired_cells(book,sheet):
                first=max(0,round((12+birth)*5))
                vis=np.flatnonzero(np.isfinite(cdk)&(cdk>0))
                smooth=rolling(cdk,first)
                cls="mitosis" if mit is not None else "unassigned" if ex is None else "terminal" if np.isclose(ex,29.2) else "preterminal"
                metadata[cls].append(dict(exit_time=ex,end=(int(vis[-1])-60)/5 if len(vis) else None,
                    final_dhb=float(cdk[-1]) if np.isfinite(cdk[-1]) and cdk[-1]>0 else None,
                    cross5=first_drop(smooth,first,5,True),cross3=first_drop(smooth,first,3,True),low5=first_drop(smooth,first,5,False)))
                current[arm].extend(current_rows(arm,ident,birth,mit,ex,cdk,cls,TRAIN_HOURS+ORIGINS+FRESH,smooth))
                selected=timed_rows(arm,ident,birth,mit,ex,cdk,apc,TRAIN_HOURS+ORIGINS+FRESH)
                if selected:
                    phase=phase_ages(cdk,apc,first)
                    for row in selected:
                        row.update(phase=phase,terminal_class=cls)
                rows.extend(selected)
            groups[arm]=rows;audit[arm]=summarize(metadata)
    finally:book.close()
    return dict(groups=groups,current=current,audit=audit)


def matrix(rows,method,mixed):
    x=design(rows,method if method in ("clock","level","two_windows") else "two_windows","timed",mixed)
    if method not in ("cdk_phase","both_phase"):return x
    cols=[x];hours=np.array([r["hour"] for r in rows])/12
    for marker in (("cdk","apc") if method=="both_phase" else ("cdk",)):
        phase=np.array([r["phase"][marker] for r in rows],float)
        phase[:,0]/=6
        cols.extend([phase,phase*hours[:,None]])
    return np.column_stack(cols)


def early_resolved(rows):
    """Only cells with a dated exit before the final frame or a recorded mitosis."""
    return [r for r in rows if r["terminal_class"] in ("mitosis","preterminal")]


def targets(rows,label):
    if label=="early_resolved":
        label="preterminal"
    return np.array([r["terminal_class"] in ("terminal","preterminal") if label=="any" else r["terminal_class"]==label for r in rows])


def train(groups,arm):
    return [r for k,rs in groups.items() if k!=arm for r in rs if r["hour"] in TRAIN_HOURS]


def freeze(source):
    fitted={}
    for arm in ARMS:
        donor=train(source["groups"],arm)
        mixed=len({r["active"] for r in donor})>1
        model={}
        for method in MODES:
            model[method]={}
            for label in LABELS:
                training=early_resolved(donor) if label=="early_resolved" else donor
                model[method][label]=coefficients(matrix(training,method,mixed),targets(training,label),
                                                  equal_weights(training),False)
        recent=train(source["current"],arm)
        y=np.array([r["exit"] for r in recent])
        weights=equal_weights(recent)
        current_only={m:coefficients(matrix(recent,m,mixed),y,weights,False) for m in ("clock","level")}
        fitted[arm]=dict(mixed=mixed,beta=model,current_only=current_only)
    return fitted


def predict_recorded_exit(fits,arm,hour,age,cdk2):
    """Forecast the source's recorded end-of-movie fate, conditional on eligibility."""
    if arm not in ARMS or arm=="DMSO" or hour not in ORIGINS+FRESH:
        raise ValueError("Choose a studied treatment and a validated decision time")
    if not 6<=age<=30 or not -12<=round(hour-age,6)<=0 or not np.isfinite(cdk2) or cdk2<=0:
        raise ValueError("Expected a positive current CDK2 ratio and a supported age since observed birth")
    fit=fits[arm]
    row=dict(hour=hour,age=age,cdk2=cdk2,active=True)
    x=matrix([row],"level",fit["mixed"])
    probability=float(expit(x@fit["current_only"]["level"])[0])
    return dict(exit_probability=probability,endpoint="exit assigned by the final movie frame (29.2 h)",
                hour=hour,age_hours=age,arm=arm)


def score_current(groups,fits,clocks):
    arms={}
    for arm,group in groups.items():
        rows=[r for r in group if r["hour"] in clocks]
        times=np.array([r["hour"] for r in rows])
        y=np.array([r["exit"] for r in rows])
        fit=fits[arm]
        predictions={m:expit(matrix(rows,m,fit["mixed"])@beta) for m,beta in fit["current_only"].items()}
        predictions["donor_rate"]=prevalence(train(groups,arm),rows,"timed")
        rates={h:np.mean(y[times==h]) for h in clocks}
        predictions["receiver_frequency"]=np.array([rates[h] for h in times])
        output={m:{str(h):measure(y[times==h],p[times==h]) for h in clocks} for m,p in predictions.items()}
        # The same normal entry point must reproduce every held treatment forecast.
        api_error=None
        if arm!="DMSO":
            api=np.array([predict_recorded_exit(fits,arm,r["hour"],r["age"],r["cdk2"])["exit_probability"] for r in rows])
            api_error=float(np.max(np.abs(api-predictions["level"])))
            if api_error>1e-12:
                raise ValueError("Public predictor differs from scored held predictions")
        arms[arm]=dict(metrics=output,cells=len({r["id"] for r in rows}),n=len(rows),maximum_api_error=api_error)
    return arms


def score(source,fitted):
    out={}
    for grid,clocks in (("primary",ORIGINS),("secondary",FRESH)):
        arms={}
        group_draws=defaultdict(list)
        for i,(arm,group) in enumerate(source["groups"].items()):
            visible=[r for r in group if r["hour"] in clocks]
            training=train(source["groups"],arm)
            fits=fitted[arm]
            results={}
            for label in LABELS:
                rows=early_resolved(visible) if label=="early_resolved" else visible
                donor=early_resolved(training) if label=="early_resolved" else training
                times=np.array([r["hour"] for r in rows])
                y=targets(rows,label)
                p={m:expit(matrix(rows,m,fits["mixed"])@fits["beta"][m][label]) for m in MODES}
                d=[dict(r,exit=bool(v)) for r,v in zip(donor,targets(donor,label))]
                p["donor_rate"]=prevalence(d,rows,"timed")
                oracle={h:np.mean(y[times==h]) for h in clocks}
                p["receiver_frequency"]=np.array([oracle[h] for h in times])
                results[label]={m:{str(h):measure(y[times==h],values[times==h]) for h in clocks} for m,values in p.items()}
                pboot=dict(blend=p["level"],two_windows=p["two_windows"],donor_rate=p["donor_rate"])
                draws=boot([dict(r,exit=bool(v)) for r,v in zip(rows,y)],pboot,"hour",443+i)
                results[label]["level_gain_95"]=intervals(draws)
                if arm!="DMSO":group_draws[label].append(draws)
            arms[arm]=dict(results=results,n=len(visible),cells=len({r["id"] for r in visible}))
        out[grid]=dict(arms=arms,current_only=score_current(source["current"],fitted,clocks),intervals={lab:intervals({k:np.mean([d[k] for d in ds],axis=0) for k in ds[0]}) for lab,ds in group_draws.items()})
    return dict(scores=out,audit=source["audit"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="stage",required=True)
    for stage,keys in (("prepare",("workbook","out")),("freeze",("source","out")),("score",("source","fit","out"))):
        cmd=sub.add_parser(stage)
        for k in keys:cmd.add_argument(k,type=Path)
        if stage=="score":cmd.add_argument("--sha256",required=True)
    cmd=sub.add_parser("predict",help="For a visible daughter with no recorded post-birth mitosis or exit, forecast an exit annotation by 29.2 h")
    cmd.add_argument("fit",type=Path)
    cmd.add_argument("--arm",required=True,choices=[a for a in ARMS if a!="DMSO"])
    cmd.add_argument("--hour",required=True,type=float,choices=ORIGINS+FRESH)
    cmd.add_argument("--age",required=True,type=float,help="Hours since the observed mitosis that produced the daughter")
    cmd.add_argument("--cdk2",required=True,type=float,help="Trailing five-frame median DHB cytoplasmic/nuclear ratio")
    a=cli.parse_args()
    if a.stage=="predict":
        try:
            print(json.dumps(predict_recorded_exit(load(a.fit)["fits"],a.arm,a.hour,a.age,a.cdk2),indent=2))
        except ValueError as exc:cli.error(str(exc))
        raise SystemExit(0)
    if a.stage=="prepare":result=prepare(a.workbook)
    elif a.stage=="freeze":result=dict(fits=freeze(load(a.source)),source_sha256=digest(a.source))
    else:
        fitted=load(a.fit)
        if digest(a.fit)!=a.sha256 or fitted["source_sha256"]!=digest(a.source):cli.error("Model or source mismatch")
        result=score(load(a.source),fitted["fits"]);result["fit_sha256"]=a.sha256
    save(a.out,result)
