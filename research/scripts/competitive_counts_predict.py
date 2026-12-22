"""Forecast cell counts on a new plate with the frozen continuous-exposure bank."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from competitive_counts import add_peers, anchor, build_prefix, forecast_model, model_matrix, upstream_dip
from competitive_counts_washout import epoch_growth, joined, project
from lineage_clock import load


def series_by_group(wells):
    series={}
    groups=defaultdict(list)
    for r in wells:
        name=r["id"]; group=r.get("replicate_group",name)
        t,y=np.asarray(r["hours"],float),np.asarray(r["counts"],float)
        if name in series or t.ndim!=1 or t.shape!=y.shape or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError("Supply unique well names, increasing finite measurement hours and aligned counts")
        series[name]=(t,y,group);groups[group].append(name)
    return series,groups


def project_plate(wells,clock,horizon,bank,dip):
    series,groups=series_by_group(wells)
    out=[]
    for name,(t,y,group) in series.items():
        p=build_prefix(t,y,clock,dip)
        if not p:
            out.append(dict(id=name,eligible=False))
            continue
        peers=[build_prefix(*series[other][:2],p["origin"],dip) for other in groups[group] if other!=name]
        row=add_peers(p,peers)
        x=model_matrix([row]); base=anchor([row],horizon)
        model=bank["selected"]
        delta=float(max(-p["start_log"],forecast_model(bank["models"][model],x,base)[0]))
        out.append(dict(id=name,eligible=True,origin=p["origin"],horizon=horizon,peer_wells=row["peer_n"],
                        model=model,log2_change=delta,predicted_count=float(max(0.,(p["start"]+1)*2**delta-1))))
    return out


def project_after_change(wells,clock,horizon,reset,bank,dip):
    """Predict relative growth beginning at an observed point in the current medium epoch."""
    series,groups=series_by_group(wells)
    output=[]
    for name,(t,y,group) in series.items():
        p=epoch_growth(t,y,clock,reset,dip)
        if not p:
            output.append(dict(id=name,eligible=False))
            continue
        peers=[epoch_growth(*series[other][:2],p["origin"],reset,dip) for other in groups[group] if other!=name]
        state=joined(p,peers);key=bank["selected"]
        delta=float(project(bank["models"][key],[state],horizon)[0] if key in bank["models"] else state[key]*horizon/24)
        output.append(dict(id=name,eligible=True,origin=p["origin"],horizon=horizon,peer_wells=state["peers"],
                           model=key,log2_change=delta,predicted_count=float(p["start"]*2**delta)))
    return output


def with_matched_history(wells,forecasts,line,dose,clock,horizon,reset,registry):
    """Use an existing completed Texas condition selected explicitly by the caller."""
    if reset!=24.:
        raise ValueError("The archived pulse ended at 24 h")
    key=f"{line}|{float(dose)}|{clock:g}|{horizon}"
    if key not in registry:
        raise ValueError("No exact line, dose, nominal landmark and horizon in the completed study")
    delta=float(registry[key][0])
    series,_=series_by_group(wells)
    output=[]
    for r in forecasts:
        if not r["eligible"]:
            output.append(r);continue
        t,y,_=series[r["id"]]
        origin_index=np.searchsorted(t,r["origin"])
        output.append(dict(r,model="matched_completed_study",log2_change=delta,
                           predicted_count=float(y[origin_index]*2**delta),prefix_forecast=r))
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",type=Path)
    cli.add_argument("wells",type=Path)
    cli.add_argument("source",type=Path,help="Directory containing the pinned Thunor DIP source")
    cli.add_argument("--clock",type=float,required=True)
    cli.add_argument("--horizon",type=int,choices=(24,48),required=True)
    cli.add_argument("--medium-change",type=float,help="Use the post-change bank and supply the last documented exchange hour")
    cli.add_argument("--match-texas-pulse",nargs=2,metavar=("CELL_LINE","DOSE_NM"),
                     help="Use a completed Texas reference for this identical single doxorubicin pulse")
    a=cli.parse_args()
    wells=json.loads(a.wells.read_text());saved=load(a.bank);bank=saved[str(a.horizon)];dip=upstream_dip(a.source)
    output=(project_plate(wells,a.clock,a.horizon,bank,dip) if a.medium_change is None else
            project_after_change(wells,a.clock,a.horizon,a.medium_change,bank,dip))
    if a.match_texas_pulse:
        line,dose=a.match_texas_pulse
        output=with_matched_history(wells,output,line,float(dose),a.clock,a.horizon,a.medium_change,saved.get("history",{}))
    print(json.dumps(output,indent=2,allow_nan=False))
