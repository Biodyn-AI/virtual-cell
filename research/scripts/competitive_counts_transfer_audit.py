"""Pair model generations on identical Texas wells and diagnose Warsaw errors by observed occupancy."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from competitive_counts import add_peers, build_prefix, upstream_dip
from competitive_counts_score import methods, stats
from competitive_counts_washout import DATES, texas_source
from competitive_counts_warsaw import read_series
from lineage_clock import load, save


def texas(raw,countbank,postfile):
    bank=load(countbank); held=load(postfile)["Texas_hold"]["rows"];dip=upstream_dip(raw)
    dated={acq:day.date().isoformat() for group in DATES.values() for acq,day in group}
    curves=defaultdict(dict)
    for plate,line,dose,arm,well,gap,t,y in texas_source(raw,True):
        curves[plate,arm][well]=t,y
    features={}
    for (plate,arm),wells in curves.items():
        for clock in (36,48,60,72,84,96,108):
            # Each Texas acquisition has one synchronized clock for all of its wells.
            common=next(iter(wells.values()))[0]
            if not all(np.array_equal(t,common) for t,_ in wells.values()):
                raise ValueError("Pair peers using their actual clocks if the acquisition is asynchronous")
            states={w:build_prefix(t,y,clock,dip) for w,(t,y) in wells.items()}
            for w,p in states.items():
                if p:
                    features[plate,arm,w,clock]=add_peers(p,[v for other,v in states.items() if other!=w])
    output={}
    for h in (24,48):
        rows=[];old=[]
        for r in held:
            if r["horizon"]!=h:continue
            p=features.get((r["plate"],r["arm"],r["well"],r["clock"]))
            if p and p["origin"]==r["origin"]:
                rows.append(dict(r,day=dated[r["plate"]]))
                old.append(dict(p,horizon=h))
        predictions=methods(bank[str(h)],old)
        current=np.array([r["start"] for r in rows])
        for key,delta in predictions.items():
            # Convert the earlier count+1 forecast to the same physical endpoint and then its fold change.
            future=(current+1)*np.exp2(delta)-1.
            if np.min(future)<=0:raise ValueError("Compared log ratios require positive forecast values")
            for r,v in zip(rows,np.log2(future/current)):
                r["p"]["v1_"+key]=float(v)
        output[str(h)]=stats(rows,{k:[r["p"][k] for r in rows] for k in rows[0]["p"]})
    return output


def warsaw(raw,path):
    series={name:(t,y) for _,name,_,_,_,_,t,y in read_series(raw)}
    rows=load(path)["forecasts"]
    buckets=defaultdict(list)
    for r in rows:
        t,y=series[r["well"]];start=y[np.searchsorted(t,r["clock"],side="right")-1]
        group="below25" if start<25 else ("25to60" if start<60 else "60plus")
        buckets[r["horizon"],group].append(r)
    return {f"{h}_{g}":stats(rs,{k:[r["p"][k] for r in rs] for k in
               ("chosen","p_w8","exponential_last3","logistic_last3","source_logistic","texas","hybrid")})
            for (h,g),rs in buckets.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","bank","post","warsaw","out"):p.add_argument(name,type=Path)
    a=p.parse_args();save(a.out,dict(Texas=texas(a.raw,a.bank,a.post),Warsaw=warsaw(a.raw,a.warsaw)))
