"""Audit the timing of missed count losses and test a fixed higher-dose warning."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from count_warning import future_loss
from count_warning_confirm import persists
from count_warning_replication import curves_for, forecast, ranking
from lineage_clock import save


def sentinel_growth(own,peer,adjacent,has_higher):
    if has_higher and own >= 0 and peer >= 0 and adjacent < 0:
        return (own + adjacent)/2
    return (own + peer)/2


def first_crossing(t,y,origin,start):
    """Return observed lower and upper bounds on time to the first 30% loss."""
    end = np.searchsorted(t,origin+24,side="left")
    for j in range(np.searchsorted(t,origin,side="right"), min(len(t),end+1)):
        if y[j]<=.7*start:
            return [float(max(t[j-1],origin)-origin),float(t[j]-origin)]
    return None


def summary(rows, name):
    ordered=np.array([r["rank"][name] for r in rows])
    budget=len(rows)*.1
    threshold=np.sort(ordered)[-int(np.ceil(budget))]
    tied=ordered==threshold
    shares=np.where(ordered>threshold,1.,np.where(tied,(budget-sum(ordered>threshold))/sum(tied),0.))
    known=np.array([r["event"] is not None for r in rows])
    positive=np.array([r["event"] is True for r in rows])
    caught=float(shares[positive].sum())
    slots=float(shares[known].sum())
    metric=ranking(ordered[known],positive[known]) if known.any() else {}
    return dict(issuable=len(rows),evaluable=int(known.sum()),events=int(positive.sum()),caught=caught,
                false_flags=slots-caught,unadjudicated_flags=float(shares[~known].sum()),
                precision=caught/slots if slots else None,recall=caught/sum(positive) if positive.any() else None,
                average_precision=metric.get("average_precision")),shares


def complete_ratio(t,y,origin):
    start=np.interp(origin,t,y) if t[0]<=origin<=t[-1] else 0
    if not start or future_loss(t,y,origin,start) is None:
        return None
    return float(np.interp(origin+24,t,y)/start)


def score_screen(curves,screen,clock):
    panels=defaultdict(lambda:defaultdict(list))
    histories=defaultdict(list)
    for (plate,line,drug,dose,well),(t,y) in curves.items():
        panels[plate,line,drug][dose].append((well,t,y))
        histories[line,drug,dose].append((plate,t,y))
    rows=forecast(curves,screen,clock)
    for r in rows:
        plate,line,drug,dose,well=[r[k] for k in ("plate","line","drug","dose","well")]
        panel=panels[plate,line,drug]
        risk=r["rank"]
        r["dose_rank"]=sorted(panel).index(dose)/max(1,len(panel)-1)
        own,peer=[-float(logit(risk[k])) for k in ("self","replica")]
        adjacent=-float(logit(risk["next_dose"])) if "next_dose" in risk else np.nan
        armed=bool(dose<max(panel) and np.isfinite(adjacent) and own>=0 and peer>=0 and adjacent<0)
        r["armed"]=armed
        risk["conditional"]=float(expit(-sentinel_growth(own,peer,adjacent,dose<max(panel))))
        if screen!="Harvard":
            continue
        origin=r["origin"]
        t,y=curves[plate,line,drug,dose,well]
        start=float(y[np.searchsorted(t,origin)])
        risk["high_count"]=start
        peer_ratio=[v for w,tt,yy in panel[dose] if w!=well and (v:=complete_ratio(tt,yy,origin)) is not None]
        if peer_ratio:
            risk["completed_peer_ratio"]=-float(np.median(peer_ratio))
        accession=plate.split("/")[0]
        history=defaultdict(list)
        for p,tt,yy in histories[line,drug,dose]:
            ac=p.split("/")[0]
            if ac!=accession and (v:=complete_ratio(tt,yy,origin)) is not None:
                history[ac].append(v)
        if history:
            risk["completed_recording_ratio"]=-float(np.mean([np.mean(a) for a in history.values()]))
        if r["event"]:
            r["onset"]=dict(crossing=first_crossing(t,y,origin,start),persistent=persists(t,y,origin,start),
                          peer_also_declined=bool(min(peer_ratio)<=.7) if peer_ratio else None,
                          count=start,own16=own,peer16=peer,adjacent16=adjacent if np.isfinite(adjacent) else None)
    if not rows:
        return None
    spatial={}
    by_recording={}
    if screen=="Harvard":
        by_plate=defaultdict(list)
        for r in rows:
            by_plate[r["plate"]].append(r["rank"]["high_count"])
        medians={p:np.median(values) for p,values in by_plate.items()}
        strata=defaultdict(list)
        for r in rows:
            r["rank"]["high_count_relative"]=float(r["rank"]["high_count"]/medians[r["plate"]])
            accession=r["plate"].split("/")[0]
            col=int(r["well"][1:])
            strata[accession,"col03_06" if 3<=col<=6 else "other_columns"].append(r)
            strata[accession,"lower_half_doses" if r["dose_rank"]<=.5 else "upper_half_doses"].append(r)
        spatial={k+"/"+g:dict(n=len(panel),evaluable=sum(v["event"] is not None for v in panel),
                    events=sum(v["event"] is True for v in panel),median_dose_rank=float(np.median([v["dose_rank"] for v in panel])))
                 for (k,g),panel in strata.items()}
        for ac in sorted({r["plate"].split("/")[0] for r in rows}):
            subset=[r for r in rows if r["plate"].split("/")[0]==ac]
            by_recording[ac]={n:summary(subset,n)[0] for n in ("pooled","conditional","high_count","high_count_relative")}
    names=sorted(set.intersection(*(set(r["rank"]) for r in rows)))
    metrics,shares={},{}
    for n in names:
        metrics[n],shares[n]=summary(rows,n)
    references={}
    for n in ("completed_peer_ratio","completed_recording_ratio"):
        subset=[r for r in rows if n in r["rank"]]
        if subset:
            references[n]={k:summary(subset,k)[0] for k in (n,"conditional","pooled","self_next_dose","next_dose")
                           if all(k in r["rank"] for r in subset)}
    signals=dict(triggered=sum(r["armed"] for r in rows),
                 triggered_events=sum(r["armed"] and r["event"] is True for r in rows))
    cases=[]
    if screen=="Harvard":
        for i,r in enumerate(rows):
            if r["event"]:
                cases.append(dict(plate=r["plate"],well=r["well"],drug=r["drug"],dose=r["dose"],dose_rank=r["dose_rank"],
                                  strict=r["strict"],origin=r["origin"],trigger=r["armed"],**r["onset"],
                                  flags={k:float(v[i]) for k,v in shares.items()}))
    return dict(metrics=metrics,references=references,signals=signals,cases=cases,by_recording=by_recording,spatial=spatial)


def run(raw,output):
    groups={"Harvard":(32,36,48,56,60,72),"HTS001":(36,48,60,72),
            "HTS031":(44,48,68,72),"Gutu":(36,48,60,72)}
    by={}
    for screen,clocks in groups.items():
        curves=curves_for(raw,screen)
        by[screen]={str(c):score_screen(curves,screen,c) for c in clocks}
    save(output,by)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.raw,a.output)
