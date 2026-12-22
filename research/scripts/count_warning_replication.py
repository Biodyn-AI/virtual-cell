"""Test same-dose early-growth pooling in independent physical-well recordings."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from count_external_onset_source import gutu
from count_warning import budget_metrics, completed_reference, future_loss, prefix, read_assay, replica_growth
from count_warning_confirm import strict_prefix
from decline_balance_source import archive_rows, digest, LIVE
from lineage_clock import save


def physical_series(rows, accession):
    measurements=defaultdict(lambda:defaultdict(list))
    for r in rows:
        drug=r["Small Molecule Name"]
        if not drug:
            continue
        key=(f'{accession}/{r["Assay Plate"]}',"MCF10A","Paclitaxel" if drug=="Taxol" else drug,
             float(r["Small Mol Concentration (uM)"]),r["Assay Well"])
        measurements[key][float(r["Time Point (hr)"])].append(float(r["Total Cell Count After Treatment"]))
    curves={}
    for key, seen in measurements.items():
        time=np.array(sorted(seen))
        curves[key]=time,np.array([np.mean(seen[t]) for t in time])
    return curves


def curves_for(raw,screen):
    if screen=="Harvard":
        curves={}
        for n in (1408,1409,1410):
            if digest(raw/f"LDS-{n}.tar.gz")!=LIVE[n]:
                raise ValueError("Unexpected Harvard recording")
            curves.update(physical_series(archive_rows(raw,n,n+18901),n))
        return curves
    if screen=="Gutu":
        return {(r["study"]+"/"+r["well"].split(":")[0],"U2OS",r["drug"],r["dose"],r["well"]):
                (r["times"],r["values"]) for r in gutu(raw,0)}
    return read_assay(raw,screen)


def forecast(curves, screen, clock):
    groups=defaultdict(lambda:defaultdict(list))
    for (plate,line,drug,dose,well),(t,y) in curves.items():
        if dose>0:
            groups[plate,line,drug][dose].append((well,t,y))
    rows=[]
    for (plate,line,drug,dose,well),(t,y) in curves.items():
        if dose<=0:
            continue
        p=prefix(t,y,clock)
        if not p or not p["eligible"]:
            continue
        panel=groups[plate,line,drug]
        v=replica_growth(panel[dose],well,p["origin"])
        if v is None:
            continue
        own=p["early"]+p["late"]
        # expit preserves the ranking; these values are solely used to rank wells.
        ranking={"self":float(expit(-own)),"replica":float(expit(-v)),
                 "pooled":float(expit(-(own+v)/2))}
        doses=sorted(d for d in panel if d!=dose)
        if doses:
            adjacent=next((d for d in doses if d>dose),doses[-1])
            alt=replica_growth(panel[adjacent],None,p["origin"])
            if alt is not None:
                ranking["next_dose"]=float(expit(-alt))
                ranking["self_next_dose"]=float(expit(-(own+alt)/2))
        event=future_loss(t,y,p["origin"],p["start"])
        rows.append(dict(screen=screen,plate=plate,line=line,drug=drug,dose=dose,well=well,clock=clock,
                             origin=p["origin"],eligible=True,strict=strict_prefix(t,y,p["origin"]),event=event,
                             rank=ranking))
    return rows


def ranking(values, y):
    m=budget_metrics(values,y)
    return {k:m[k] for k in ("average_precision","precision10","recall10")}


def paired_ap(rows):
    chemicals=sorted({r["drug"] for r in rows})
    if len({r["drug"] for r in rows if r["event"]})<3:
        return None
    y=np.array([r["event"] for r in rows])
    ix=np.array([chemicals.index(r["drug"]) for r in rows])
    orders=[]
    for name in ("pooled","self"):
        values=np.array([r["rank"][name] for r in rows])
        order=np.argsort(-values)
        ends=np.r_[np.flatnonzero(np.diff(values[order])!=0),len(order)-1]
        orders.append((order,ends))
    rng=np.random.default_rng(991)
    delta=[]
    for _ in range(500):
        mult=np.bincount(rng.integers(len(chemicals),size=len(chemicals)),minlength=len(chemicals))[ix]
        if not mult[y].sum():
            continue
        ap=[]
        for order,ends in orders:
            count=np.cumsum(mult[order])[ends]
            hits=np.cumsum((mult*y)[order])[ends]
            ap.append(np.sum(np.diff(np.r_[0,hits])*hits/np.maximum(1,count))/hits[-1])
        delta.append(ap[0]-ap[1])
    return np.percentile(delta,[2.5,97.5]).tolist()


def evaluate(rows):
    # Each eligibility stratum defines its own pool of completed reference wells.
    rows=[dict(r) for r in rows]
    completed_reference(rows)
    y=[r["event"] for r in rows]
    models=sorted(set.intersection(*(set(r["rank"]) for r in rows)))
    refs={}
    for name in ("completed_same_dose","completed_other_dose","completed_other_plate"):
        subset=[r for r in rows if name in r["references"]]
        if subset:
            truth=[r["event"] for r in subset]
            refs[name]=dict(n=len(truth),events=sum(truth),
                            metrics={k:ranking([r["rank"][k] for r in subset],truth) for k in models})
            refs[name]["metrics"][name]=ranking([r["references"][name] for r in subset],truth)
    return dict(n=len(rows),events=sum(y),drugs=len({r["drug"] for r in rows}),
                event_drugs=len({r["drug"] for r in rows if r["event"]}),
                metrics={k:ranking([r["rank"][k] for r in rows],y) for k in models},
                pooled_minus_self_95=paired_ap(rows),completed=refs)


def allocated(rows):
    """Spend the review budget before considering whether the future endpoint was measured."""
    if not rows:
        return None
    risk=np.array([r["rank"]["pooled"] for r in rows])
    capacity=len(rows)*.1
    boundary=np.sort(risk)[-int(np.ceil(capacity))]
    shares=np.where(risk>boundary,1.,np.where(risk==boundary,(capacity-sum(risk>boundary))/sum(risk==boundary),0.))
    observed=np.array([r["event"] is not None for r in rows])
    positive=np.array([r["event"] is True for r in rows])
    return dict(issuable=len(rows),evaluable=int(observed.sum()),review_slots=capacity,
                evaluated_flags=float(shares[observed].sum()),events=int(positive.sum()),
                caught=float(shares[positive].sum()))


def run(raw,output):
    scores={}
    for screen,clocks in {"Harvard":(32,36,56,60),"Gutu":(32,36,56,60),
                          "HTS001":(32,36,56,60),"HTS031":(44,68)}.items():
        curves=curves_for(raw,screen)
        scores[screen]={}
        for clock in clocks:
            issued=forecast(curves,screen,clock)
            rows=[r for r in issued if r["event"] is not None]
            strict=[r for r in rows if r["strict"]]
            scores[screen][str(clock)]=dict(all=evaluate(rows) if rows else None,
                                            strict=evaluate(strict) if strict else None,rows=rows,
                                            deployed_budget=allocated(issued),
                                            strict_deployed_budget=allocated([r for r in issued if r["strict"]]))
    save(output,scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.raw,a.output)
