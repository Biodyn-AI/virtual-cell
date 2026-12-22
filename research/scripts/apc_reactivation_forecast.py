"""Use measured CDK2 to forecast subsequent reactivation of the paired APC/C reporter."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit

from cdk2_exit_benchmark import boot, design, prevalence, summary
from cdk2_exit_source import ARMS, PRIMARY, SHEETS, SOURCE_SHA, TRAIN_HOURS, paired_cells, rolling, timed_rows
from lineage_clock import load, save
from phase_exit_landmark import FRESH, independent_timer, matrix as phase_matrix, phase_ages, timer_input
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights
from rb_lineage_division import coefficients
from terminal_exit_audit import first_drop

RULES={"primary":(.2,.8),"wide":(.3,.7)}
NEW=(2.6,8.6,14.6)
MODELS=("clock","level","two_windows","prior_apc","current_apc","paired_lagged","paired_current",
        "cdk_drop","apc_rise","apc_rise_lagged","cascade_lagged","cascade_current")


def observed_apc(cdk,apc,first):
    # APC/C can be exactly zero. Shift it through the positive-ratio median and
    # restore the raw current-frame mask, including missing DHB visibility.
    valid=np.isfinite(cdk)&(cdk>0)&np.isfinite(apc)&(apc>=0)
    med=rolling(np.where(valid,apc+1.,np.nan),first)-1.
    return np.where(valid,med,np.nan)


def first_reactivation(observed,first,mitosis,low,high):
    low_run=high_run=0
    ready=None
    stop=len(observed) if mitosis is None else min(len(observed),round((12+mitosis)*5))
    for i in range(first,stop):
        if ready is None:
            low_run=low_run+1 if observed[i]<=low else 0
            if low_run==3:
                ready=i
        elif i>=60:
            high_run=high_run+1 if observed[i]>=high else 0
            if high_run==5:
                return ready,i
    return ready,None


def drop_confirmation(smoothed,raw,first,mitosis):
    """Fifth visible low DHB frame, with the same mitosis cutoff as APC/C."""
    stop=len(raw) if mitosis is None else max(0,round((12+mitosis)*5))
    valid=np.isfinite(raw[:stop])&(raw[:stop]>0)
    start=first_drop(np.where(valid,smoothed[:stop],np.nan),first,5,True)
    return None if start is None else 60+round(start*5)+4


def cascade_features(apc,ready,frame,drop,threshold):
    """Elapsed time after DHB decline and a strictly prefix-only APC/C slope and runs."""
    fallen=drop is not None and drop<=frame
    cdk=[int(fallen),min(12,(frame-drop)/5) if fallen else 0.]
    if frame<ready or not np.isfinite(apc[frame]):
        return [*cdk,0.,0.,0.,0.,1.]
    prefix=apc[max(ready,frame-30):frame+1]
    def run_above(cut):
        last=np.flatnonzero(~(prefix>=cut))
        return len(prefix) if not len(last) else len(prefix)-1-last[-1]
    lagged=frame-5>=ready and np.isfinite(apc[frame-5])
    return [*cdk,float(apc[frame]-apc[frame-5]) if lagged else 0.,
            run_above(threshold/2)/5.,run_above(threshold)/5.,float(apc[frame]),int(not lagged)]


def describe(records):
    output={}
    for name,cells in records.items():
        paired=[(r["react"],r["dhb"]) for r in cells if r["react"] is not None and r["dhb"] is not None]
        def median(values):
            return float(np.median(values)) if values else None
        output[name]=dict(cells=len(cells),low=sum(r["low"] is not None for r in cells),
            reactivated=sum(r["react"] is not None for r in cells),paired=len(paired),
            median_reactivation=median([r["react"] for r in cells if r["react"] is not None]),
            median_paired_lag=median([a-d for a,d in paired]),react_after_drop=sum(a>d for a,d in paired),
            reacted_by_24=sum(r["react"] is not None and r["react"]<=24 for r in cells))
    return output


def prepare(workbook,phase,timer_dir):
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Unexpected Cornwell source")
    timer=independent_timer(timer_dir)
    book=load_workbook(workbook,read_only=True,data_only=True)
    groups={name:{} for name in RULES};audit={name:{} for name in RULES};examples={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            visits=defaultdict(list)
            for row in phase["groups"][arm]:
                visits[row["id"]].append(row)
            traces={name:defaultdict(list) for name in RULES}
            for name in RULES:
                groups[name][arm]=[]
            for ident,birth,mitosis,exit_hour,cdk,apc in paired_cells(book,sheet):
                first=max(0,round(5*(12+birth)))
                observed=observed_apc(cdk,apc,first)
                drop=drop_confirmation(rolling(cdk,first),cdk,first,mitosis)
                extra=timed_rows(arm,ident,birth,mitosis,exit_hour,cdk,apc,NEW)
                if extra:
                    phase_at_treatment=phase_ages(cdk,apc,first)["apc"]
                    for row in extra:
                        row["apc_race"]=timer_input(phase_at_treatment,row["hour"],timer)
                decisions=[*visits.get(ident,()),*extra]
                fate=("mitosis" if mitosis is not None else "unassigned" if exit_hour is None else
                      "terminal" if np.isclose(exit_hour,29.2) else "earlier")
                for name,(low,high) in RULES.items():
                    ready,event=first_reactivation(observed,first,mitosis,low,high)
                    traces[name][fate].append(dict(low=ready,react=None if event is None else (event-60)/5,dhb=None if drop is None else (drop-60)/5))
                    for row in decisions:
                        frame=round((row["hour"]+12)*5)
                        if ready is None or ready>frame or (event is not None and event<=frame) or not np.isfinite(observed[frame]):
                            continue
                        positive=event is not None and event<=frame+30
                        # A documented first division is a competing outcome. A
                        # source exit timestamp alone cannot establish APC/C state.
                        resolved=positive or (mitosis is not None and mitosis<=row["hour"]+6) or np.isfinite(observed[frame+30])
                        stop=frame+30 if mitosis is None else min(frame+30,round(5*(mitosis+12))-1)
                        contiguous=positive or bool(np.all(np.isfinite(observed[frame:stop+1])))
                        present=cascade_features(observed,ready,frame,drop,high)
                        lagged=cascade_features(observed,ready,frame-6,drop,high)
                        enrolled=dict(row,exit=positive,resolved=bool(resolved),contiguous=contiguous,
                                      present=present,lagged=lagged,already_high=bool(present[4]>0))
                        groups[name][arm].append(enrolled)
                        key=(name,arm,row["hour"])
                        if arm!="DMSO" and row["hour"] not in TRAIN_HOURS and key not in examples:
                            prefix=dict(dhb=cdk[:frame+1],apc=apc[:frame+1],no_recorded_fate=True)
                            examples[key]=(birth,prefix,enrolled)
            for name in RULES:
                audit[name][arm]=describe(traces[name])
    finally:
        book.close()
    return dict(groups=groups,audit=audit,examples=examples)


def features(rows,method,mixed):
    if method in ("clock","level","two_windows"):
        return design(rows,method,"timed",mixed)
    if method=="cdk_drop":
        return np.column_stack([design(rows,"level","timed",mixed),[r["present"][:2] for r in rows]])
    if method in ("apc_rise","apc_rise_lagged","cascade_lagged","cascade_current"):
        basis="clock" if method.startswith("apc_rise") else "level"
        state="lagged" if method.endswith("lagged") else "present"
        first=2 if method.startswith("apc_rise") else 0
        return np.column_stack([design(rows,basis,"timed",mixed),[r[state][first:] for r in rows]])
    current=method in ("paired_current","current_apc")
    base=design(rows,"clock" if method in ("prior_apc","current_apc") else "two_windows","timed",mixed)
    marker="apc" if current else "lag_apc"
    prior="prior_apc" if current else "lag_prior_apc"
    apc=np.array([r[marker] for r in rows]);change=apc-np.array([r[prior] for r in rows])
    hour=np.array([r["hour"] for r in rows])/12
    return np.column_stack([base,apc,change,np.maximum(change,0),apc*hour,change*hour])



def forecast(fits,rule,arm,hour,birth,prefix):
    """Apply the frozen other-treatment model using paired measurements through the decision."""
    if rule not in RULES or arm not in ARMS or arm=="DMSO" or hour not in NEW+FRESH+PRIMARY:
        raise ValueError("Choose a tested rule, treatment, and decision time")
    if not np.isfinite(birth) or not -12<=birth<=0 or not 6<=round(hour-birth,1)<=30:
        raise ValueError("Birth time or age is outside the tested cohort")
    if prefix.get("no_recorded_fate") is not True:
        raise ValueError("Only daughters with no previous division or recorded exit are eligible")
    frame=round(5*(12+hour))
    cdk=np.asarray(prefix["dhb"],float);apc=np.asarray(prefix["apc"],float)
    if cdk.shape!=(frame+1,) or apc.shape!=cdk.shape:
        raise ValueError("The paired trace prefix must span -12 h through the decision at 12-minute intervals")
    first=round(5*(12+birth))
    observed=observed_apc(cdk,apc,first)
    low,high=RULES[rule]
    ready,event=first_reactivation(observed,first,None,low,high)
    if ready is None or event is not None or not np.isfinite(observed[-1]):
        raise ValueError("Require an observed low state, current visibility, and no previous confirmed reactivation")
    # The shared historical extractor also stores a follow-up flag. A missing
    # future placeholder enables its prefix-only features; the flag is discarded.
    rows=timed_rows(arm,0,birth,None,None,np.pad(cdk,(0,30),constant_values=np.nan),
                    np.pad(apc,(0,30),constant_values=np.nan),[hour])
    if not rows:
        raise ValueError("Required current and historical reporter windows lack valid measurements")
    drop=drop_confirmation(rolling(cdk,first),cdk,first,None)
    rows[0].update(present=cascade_features(observed,ready,frame,drop,high),
                   lagged=cascade_features(observed,ready,frame-6,drop,high))
    fit=fits[rule][arm]
    probs={m:float(expit(features(rows,m,fit["mixed"])@b)[0]) for m,b in fit["beta"].items()}
    probs["apc_bins"]=float(bin_predictions(rows,fit["bins"])[0])
    return dict(endpoint="APC/C reactivation confirmed within six hours",threshold=high,arm=arm,probabilities=probs)

LEVEL_BINS=(.1,.2,.35,.5,.65,.75,.85,.95)
SLOPE_BINS=(-.10,-.02,.02,.10)


def reporter_bins(rows):
    current=np.array([r["present"] for r in rows])
    return np.digitize(current[:,5],LEVEL_BINS),np.digitize(current[:,2],SLOPE_BINS)


def fit_bins(rows):
    level,slope=reporter_bins(rows)
    clock=np.searchsorted(TRAIN_HOURS,[r["hour"] for r in rows])
    weights=equal_weights(rows)
    counts=np.zeros((len(TRAIN_HOURS),len(LEVEL_BINS)+1,len(SLOPE_BINS)+1))
    events=np.zeros_like(counts)
    np.add.at(counts,(clock,level,slope),weights)
    np.add.at(events,(clock,level,slope),weights*np.array([r["exit"] for r in rows]))
    # Shrink sparse bins toward same-clock and then same-clock/level rates.
    base=np.sum(events,axis=(1,2))/np.sum(counts,axis=(1,2))
    grouped=(events.sum(2)+12*base[:,None])/(counts.sum(2)+12)
    return ((events+12*grouped[:,:,None])/(counts+12)).tolist()


def bin_predictions(rows,fitted):
    grid=np.asarray(fitted)
    level,slope=reporter_bins(rows)
    return np.array([np.interp(r["hour"],TRAIN_HOURS,grid[:,l,s])
                     for r,l,s in zip(rows,level,slope)])


def fit(groups):
    output={}
    for held in groups:
        donors=[r for arm,rows in groups.items() if arm!=held for r in rows if r["hour"] in TRAIN_HOURS]
        mixed=len({r["active"] for r in donors})>1
        y=np.array([r["exit"] for r in donors]);weights=equal_weights(donors)
        output[held]=dict(mixed=mixed,bins=fit_bins(donors),beta={m:coefficients(features(donors,m,mixed),y,weights,False) for m in MODELS})
    return output


def per_rule(groups,models,previous):
    output={}
    for grid,clocks in (("first",FRESH),("second",PRIMARY),("additional",NEW)):
        arms={};intervals=[];marker_intervals=[]
        for i,(arm,source) in enumerate(groups.items()):
            rows=[r for r in source if r["hour"] in clocks]
            donors=[r for a,g in groups.items() if a!=arm for r in g if r["hour"] in TRAIN_HOURS]
            model=models[arm]
            p={m:expit(features(rows,m,model["mixed"])@beta) for m,beta in model["beta"].items()}
            p["apc_bins"]=bin_predictions(rows,model["bins"])
            rate=prevalence(donors,rows,"timed")
            p["donor_rate"]=rate
            p["active_donor_rate"]=prevalence([r for r in donors if r["active"]],rows,"timed")
            realized={h:np.mean([r["exit"] for r in rows if r["hour"]==h]) for h in clocks}
            p["receiver_frequency"]=[realized[r["hour"]] for r in rows]
            prior=previous[arm]
            p["previous_annotation_model"]=expit(phase_matrix(rows,"two_windows",prior["mixed"])@prior["beta"]["two_windows"])
            p["native_timer"]=[q if r["apc_race"][1] else r["apc_race"][0] for r,q in zip(rows,rate)]
            p={m:np.array(v) for m,v in p.items()}
            subsets={}
            for name,keep in (("all",np.ones(len(rows),bool)),("resolved",np.array([r["resolved"] for r in rows])),
                              ("contiguous",np.array([r["contiguous"] for r in rows])),
                              ("not_yet_high",np.array([not r["already_high"] for r in rows]))):
                selected=[r for r,k in zip(rows,keep) if k]
                subsets[name]=summary(selected,{m:v[keep] for m,v in p.items()},"hour")
            if arm!="DMSO":
                intervals.append(boot(rows,{"blend":p["two_windows"],"donor_rate":rate,"two_windows":p["level"]},"hour",1511+i))
                marker_intervals.append(boot(rows,{"blend":p["apc_rise"],"donor_rate":rate,
                    "two_windows":p["current_apc"],"neighbors":p["apc_bins"]},"hour",1511+i))
            arms[arm]=dict(cells=len({r["id"] for r in rows}),scores=subsets,
                           positives_already_high=sum(r["exit"] and r["already_high"] for r in rows))
        ci={key:np.quantile(np.mean([r[key] for r in intervals],axis=0),[.025,.975]).tolist() for key in intervals[0]}
        marker_ci={key:np.quantile(np.mean([r[key] for r in marker_intervals],axis=0),[.025,.975]).tolist()
                   for key in marker_intervals[0]}
        output[grid]=dict(arms=arms,apc_rise_gain_95={"donor_rate":marker_ci["donor_rate"],
                          "current_apc":marker_ci["two_windows"],"apc_bins":marker_ci["neighbors"]},two_windows_gain_95={"donor_rate":ci["donor_rate"],"current_cdk2":ci["two_windows"]})
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("workbook","phase_table","phase_fit","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--timer-dir",type=Path,help="Directory of original workbook 11; defaults to the paired workbook directory")
    a=cli.parse_args()
    previous=load(a.phase_fit)
    if digest(a.phase_table)!=previous["source_sha256"]:
        cli.error("Phase trajectory inputs do not match the frozen model")
    reconstructed=prepare(a.workbook,load(a.phase_table),a.timer_dir or a.workbook.parent)
    fits={k:fit(g) for k,g in reconstructed["groups"].items()}
    scores={k:per_rule(g,fits[k],previous["fits"]) for k,g in reconstructed["groups"].items()}
    max_error=0.
    for (rule,arm,hour),(birth,prefix,row) in reconstructed["examples"].items():
        prediction=forecast(fits,rule,arm,hour,birth,prefix)["probabilities"]
        model=fits[rule][arm]
        max_error=max(max_error,abs(float(bin_predictions([row],model["bins"])[0])-prediction["apc_bins"]))
        for m,b in model["beta"].items():
            expected=float(expit(features([row],m,model["mixed"])@b)[0])
            max_error=max(max_error,abs(expected-prediction[m]))
    if max_error>1e-12 or len(reconstructed["examples"])!=54:
        raise ValueError("Held trace checks did not reproduce all rules, treatments and decision times")
    save(a.output,dict(source_sha256=SOURCE_SHA,phase_sha256=digest(a.phase_fit),
                       public_checks=dict(cells_by_rule_arm_clock=len(reconstructed["examples"]),max_error=max_error),
                       audit=reconstructed["audit"],scores=scores,fits=fits))


if __name__=="__main__":
    main()
