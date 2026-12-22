"""Forecast measured occupancy using an externally known capacity and audit the IncucyteDRC plates."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.special import expit

from competitive_counts import checked, upstream_dip
from competitive_counts_challengers import predict_direct
from competitive_counts_score import stats
from competitive_counts_washout import baselines, epoch_growth, joined, project, regression
from lineage_clock import load, save


CHAPMAN=(
    ("MDA-MB-468","example.PlateMap","555152c6d9a2fbf0316a75b8f4c8d4c8979612a605d7afb08f0d41073c84e9c7",
     "example_data.txt","6696eb8289a1fbd06f818bf6b53bdebaf80a953ec21394bc560c5d746a3c3edb"),
    ("T47D","example2.PlateMap","064491d0eecc7cb79deca9f4eace159f16304567d400ab17d7d94ab40781f25e",
     "example_data2.txt","8bc2d91bf9ae7a086c0aa01f710755c80b37bf447534cddeb22e356f11dd4ed8"),
)


def density_change(times,values,clock,h,capacity,window,law):
    if not np.isfinite(capacity) or capacity<=0:
        raise ValueError("Provide a finite positive capacity in the same units as the observations")
    prefix=np.searchsorted(times,clock,side="right")
    t=times[:prefix];y=values[:prefix]
    if len(t)<3 or np.any(np.diff(t)<=0):
        raise ValueError("Three ordered observations are required")
    n=3 if window=="last3" else max(3,int(np.sum(t>=t[-1]-window)))
    t=t[-n:];y=y[-n:]
    if np.any(y<=0) or not np.isfinite(y).all():
        raise ValueError("Every selected observation must be finite and positive")
    if (y>=capacity).any() or law=="exponential":
        # The logit and log-log transforms are undefined at their asymptote.
        return float(min(np.log2(capacity/y[-1]),regression(t,np.log2(y))*h/24))
    if law=="logistic":
        z=np.log(y/(capacity-y))
        future=capacity*expit(z[-1]+regression(t,z)*h/24)
    elif law=="gompertz":
        z=np.log(-np.log(y/capacity))
        future=capacity*np.exp(-np.exp(np.clip(z[-1]+regression(t,z)*h/24,-20,6)))
    else:
        raise ValueError("Expected logistic, gompertz or exponential")
    return float(np.log2(max(future,np.finfo(float).tiny)/y[-1]))


def chapman(raw):
    for line,mapfile,maphash,infile,inhash in CHAPMAN:
        wells={}
        names=ET.parse(checked(raw/("chapman-"+mapfile),maphash))
        for well in names.iter("well"):
            items=well.findall("./items/wellItem")
            if items:
                info={v.get("type"):(v.find("referenceItem").get("description"),v.get("concentration"))
                      for v in items}
                group,conc=info["Compound"]
                medium=info.get("GrowthCondition",("",None))[0]
                wellid=chr(ord("A")+int(well.get("row")))+str(1+int(well.get("col")))
                wells[wellid]=(group+"|"+medium,float(conc or 0.))
        with checked(raw/("chapman-"+infile),inhash).open() as stream:
            while True:
                line0=stream.readline()
                if not line0:raise ValueError("Raw Incucyte file lacks time header")
                if line0.startswith("Date Time"):break
            reader=csv.DictReader(stream,fieldnames=line0.rstrip().split("\t"),delimiter="\t")
            records=[r for r in reader if r.get("Elapsed")]
        t=np.array([float(r["Elapsed"]) for r in records])
        groups=defaultdict(dict)
        for well,(group,dose) in wells.items():
            if well in records[0]:
                y=np.array([float(r[well]) if r[well] else np.nan for r in records])
                groups[group,dose][well]=y
        yield line,t,groups


def evaluate(raw,post,challenge,out):
    bank=load(post);direct=load(challenge);dip=upstream_dip(raw)
    rows=[]
    for line,t,groups in chapman(raw):
        for (group,dose),series in groups.items():
            for clock in (36,60,84,108):
                cache={w:epoch_growth(t,y,clock,0.,dip) for w,y in series.items()}
                for name,y in series.items():
                    p=cache[name]
                    if not p:continue
                    state=joined(p,[s for w,s in cache.items() if w!=name])
                    for h in (24,48):
                        index=np.searchsorted(t,p["origin"]+h)
                        if index>=len(t) or (t[index]!=p["origin"]+h and t[index]-t[index-1]>12):continue
                        y1=float(np.interp(p["origin"]+h,t,y))
                        if not np.isfinite(y1) or y1<=0:continue
                        pred={k:float(v[0]) for k,v in baselines([state],h).items()}
                        b=bank[str(h)];key=b["selected"]
                        pred["texas"]=float(project(b["models"][key],[state],h)[0]) if key in b["models"] else pred[key]
                        for k,v in direct[str(h)].items():pred[k]=float(predict_direct(v["model"],[state])[0])
                        for law in ("exponential","gompertz","logistic"):
                            for width in ("last3",16,24):
                                pred[f"{law}_{width}"]=density_change(t,y,p["origin"],h,100.,width,law)
                        pred={k:min(v,float(np.log2(100./p["start"]))) for k,v in pred.items()}
                        pred["chosen"]=pred["logistic_last3"]
                        rows.append(dict(plate=line,well=name,drug=group,dose=dose,horizon=h,clock=clock,
                                         occupancy=p["start"],y=float(np.log2(y1/p["start"])),p=pred))
    summaries={}
    for h in (24,48):
        panel=[r for r in rows if r["horizon"]==h]
        subsets={"all":panel}
        for line in sorted({r["plate"] for r in panel}):
            subsets[line]=[r for r in panel if r["plate"]==line]
        summaries[str(h)]={k:stats(v,{m:[r["p"][m] for r in v] for m in v[0]["p"]}) for k,v in subsets.items()}
    save(out,dict(scores=summaries,forecasts=rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("score")
    for k in ("raw","post","challenge","out"):p.add_argument(k,type=Path)
    p=sub.add_parser("predict")
    p.add_argument("series",type=Path,help="JSON with hours and counts arrays")
    for k in ("clock","horizon","capacity"):p.add_argument("--"+k,type=float,required=True)
    a=cli.parse_args()
    if a.mode=="score":evaluate(a.raw,a.post,a.challenge,a.out)
    else:
        r=json.loads(a.series.read_text());t=np.asarray(r["hours"],float);y=np.asarray(r["counts"],float)
        if t.ndim!=1 or t.shape!=y.shape or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError("Supply aligned counts and strictly increasing finite times")
        change=density_change(t,y,a.clock,a.horizon,a.capacity,"last3","logistic")
        p=np.searchsorted(t,a.clock,side="right")-1
        print(json.dumps(dict(origin=float(t[p]),log2_change=change,predicted_value=float(y[p]*2**change))))
