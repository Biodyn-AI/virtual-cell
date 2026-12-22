"""Bound six-hour forecast comparisons when a final-frame exit has no reliable timestamp."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit

from cdk2_exit_benchmark import design, prevalence
from cdk2_exit_source import ARMS, PRIMARY, SHEETS, SOURCE_SHA, TRAIN_HOURS, paired_cells, rolling
from lineage_clock import load, save
from phase_exit_landmark import FRESH, matrix
from rb_independent_division import digest
from terminal_exit_audit import first_drop


def inside_window(hour, event):
    # All movie times are on a 12-minute clock. Integer ticks avoid boundary drift.
    return event is not None and round(5*hour)<round(5*event)<=round(5*hour)+30


def minimum_reassignments(base, options):
    """Smallest number of displaced terminal labels that erase the observed advantage."""
    if base==0:
        return 0
    direction=-np.sign(base)
    best_per_cell=sorted((max(0.,*(direction*x for x in choices))
                          for choices in options.values()),reverse=True)
    total=0.
    for i,gain in enumerate(best_per_cell,1):
        total+=gain
        if total>=abs(base):
            return i
    return None


def sensitivity(ids, recorded, uncertain, weights, forecast, reference):
    """Sharp range for mean squared error(reference) minus error(forecast).

    Flipping y from zero to one changes squared-error advantage by 2*(p-q).
    Each cell may flip one eligible window or none. Its minimum and maximum
    can therefore be selected independently of all other cells.
    """
    if np.any(recorded & uncertain):
        raise ValueError("Only previously negative windows can be reassigned")
    base=float(np.sum(weights*((reference-recorded)**2-(forecast-recorded)**2)))
    options=defaultdict(list)
    for i in np.flatnonzero(uncertain):
        options[ids[i]].append(2*weights[i]*(forecast[i]-reference[i]))
    return {"range":[base+sum(min(0.,*v) for v in options.values()),
                     base+sum(max(0.,*v) for v in options.values())],
            "minimum_cells_to_reverse":minimum_reassignments(base,options)}


def event_metadata(workbook):
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Unexpected original ED3a workbook")
    book=load_workbook(workbook,read_only=True,data_only=True)
    events={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            for ident,birth,mitosis,exit_hour,dhb,_ in paired_cells(book,sheet):
                if mitosis is not None and exit_hour is not None:
                    raise ValueError("Division and exit both assigned to the same cell")
                visible=np.flatnonzero(np.isfinite(dhb)&(dhb>0))
                final=exit_hour is not None and np.isclose(exit_hour,29.2)
                drops={}
                if final:
                    first=max(0,round(5*(12+birth)))
                    smoothed=rolling(dhb,first)
                    drops={k:first_drop(smoothed,first,k,True) for k in (3,5)}
                events[(arm,ident)]=dict(final=final,exit_hour=exit_hour,
                    unassigned=mitosis is None and exit_hour is None,
                    last_hour=(visible[-1]-60)/5 if len(visible) else None,drops=drops)
    finally:
        book.close()
    return events


def evaluate(groups,events,clocks,phase_fits,history_fits):
    if not np.allclose(np.diff(clocks),6):
        raise ValueError("One cell can label at most one nonoverlapping forecast window")
    ids=[];weights=[];recorded=[];uncertain=[];lost=[];proxy={k:[] for k in (3,5)}
    predictions=defaultdict(list)
    for arm,source in groups.items():
        if arm=="DMSO":
            continue
        rows=[r for r in source if r["hour"] in clocks]
        times=np.array([r["hour"] for r in rows])
        donor=[r for a,g in groups.items() if a!=arm for r in g if r["hour"] in TRAIN_HOURS]
        hist=history_fits[arm];phase=phase_fits[arm]
        rates=prevalence(donor,rows,"timed")
        pred={k:expit(design(rows,k,"timed",hist["mixed"])@hist["beta"][k]) for k in ("clock","level")}
        for k in ("two_windows","cdk_phase"):
            pred[k]=expit(matrix(rows,k,phase["mixed"])@phase["beta"][k])
        pred["native_timer"]=[base if r["apc_race"][1] else r["apc_race"][0] for r,base in zip(rows,rates)]
        pred["donor_rate"]=rates
        for name,values in pred.items():
            predictions[name].extend(values)
        denominator={h:3*len(clocks)*sum(times==h) for h in clocks}
        for r in rows:
            key=(arm,r["id"])
            h=r["hour"];e=events[key]
            y=inside_window(h,e["exit_hour"])
            if y!=r["exit"]:
                raise ValueError("Reconstructed timestamp differs from frozen label")
            ids.append(key);weights.append(1/denominator[h]);recorded.append(y)
            uncertain.append(e["final"])
            lost.append(e["unassigned"] and e["last_hour"] is not None and e["last_hour"]<h+6-1e-8)
            for k in proxy:
                proxy[k].append(inside_window(h,e["drops"][k]) if e["final"] else y)
    p={k:np.array(v) for k,v in predictions.items()}
    w=np.array(weights);y=np.array(recorded);terminal=np.array(uncertain);incomplete=np.array(lost)
    if not np.isclose(w.sum(),1):
        raise ValueError("Arms and decision times must receive equal weight")
    outcomes={"recorded":y,**{f"drop_{k}":np.array(v) for k,v in proxy.items()}}
    scores={key:{m:float(np.dot(w,(v-labels)**2)) for m,v in p.items()} for key,labels in outcomes.items()}
    contrasts={}
    for candidate,reference in (("level","clock"),("two_windows","donor_rate"),("cdk_phase","two_windows"),
                                ("native_timer","donor_rate"),("native_timer","two_windows")):
        key=candidate+"_vs_"+reference
        contrasts[key]={k:v[reference]-v[candidate] for k,v in scores.items()}
        for which,mask in (("terminal_bounds",terminal),("terminal_and_lost_bounds",terminal|incomplete)):
            contrasts[key][which]=sensitivity(ids,y,mask,w,p[candidate],p[reference])
    return dict(decisions=len(ids),cells=len(set(ids)),terminal_cells=len({i for i,u in zip(ids,terminal) if u}),
                possible_unassigned_losses=int(incomplete.sum()),
                positives={key:int(v.sum()) for key,v in outcomes.items()},brier=scores,gains=contrasts)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("workbook","phase_table","phase_fit","history_fit","output"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    phase=load(a.phase_fit);history=load(a.history_fit)
    if digest(a.phase_table)!=phase["source_sha256"] or history["sources"][0]!=SOURCE_SHA:
        cli.error("Frozen inputs and the original reporter source must match")
    groups=load(a.phase_table)["groups"]
    events=event_metadata(a.workbook)
    scores={k:evaluate(groups,events,clocks,phase["fits"],history["timed"])
            for k,clocks in (("original",PRIMARY),("second",FRESH))}
    save(a.output,dict(scores=scores,phase_sha256=digest(a.phase_fit),
                       history_sha256=digest(a.history_fit),workbook_sha256=SOURCE_SHA))


if __name__=="__main__":
    main()
