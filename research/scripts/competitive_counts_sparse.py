"""Challenge frozen growth forecasts on the two daily-counted Swedish suspension cell lines."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
from pathlib import Path
import tomllib
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

from competitive_counts import checked, upstream_dip
from competitive_counts_challengers import predict_direct
from competitive_counts_score import stats
from competitive_counts_washout import baselines, epoch_growth, joined, project, regression
from lineage_clock import load, save


SOURCE="swedish-ratrack-dccd22fe.zip"
DIGEST="9c3887f0e4ca74d924bddc815c1f67156f5caa5b56ba13fd5a9460bb3c6a0250"


def daily_visits(records):
    visits=[]
    for r in sorted(records,key=lambda x:float(x["time"])):
        hour=float(r["time"])*24
        cells=float(r["count"])*float(r["dilute1"] or 1)/(float(r["sample1"])*float(r["sample2"]))
        if not visits or hour-visits[-1][0][0]>=2:
            visits.append([])
        visits[-1].append((hour,cells))
    times=np.array([max(v[0] for v in values) for values in visits])
    return times-times[0],np.array([np.mean([v[1] for v in values]) for values in visits])


def endpoint(t,origin,h):
    index=int(np.argmin(abs(t-origin-h)))
    return index if abs(t[index]-origin-h)<=4 else None


def sparse_rates(t,y,origin,capacity):
    selected=(t<=origin)&(t>=0)
    tt=t[selected][-4:]; yy=y[selected][-4:]
    z=np.log2(yy)
    median3=float(np.median(24*np.diff(z)/np.diff(tt)))
    slope3=regression(tt[-3:],z[-3:])
    out=dict(median3=median3,last3=slope3)
    inside=(yy[-3:]<capacity).all()
    for h in (24,48):
        if inside:
            logit=np.log(yy[-3:]/(capacity-yy[-3:]))
            rate=regression(tt[-3:],logit)
            delta=np.log2(capacity*expit(logit[-1]+rate*h/24)/yy[-1])
        else:
            delta=24*(z[-1]-z[-2])/(tt[-1]-tt[-2])*h/24
        out["capacity"+str(h)]=float(delta)
    return out


def dataset(raw):
    with ZipFile(checked(raw/SOURCE,DIGEST)) as archive:
        def content(suffix):
            return archive.read(next(p for p in archive.namelist() if p.endswith(suffix))).decode()
        for line in ("kcl22","k562"):
            info=tomllib.loads(content("/"+line+".toml"))
            capacity=1/info["simulation_params"]["deathrate_interaction"]
            records=defaultdict(list)
            for r in csv.DictReader(StringIO(content("/"+line+".csv"))):
                records[r["name"]].append(r)
            for i,group in enumerate(info["abc_params"]["birthrate_coupling_sets"]):
                names=[group] if isinstance(group,str) else group
                yield line,str(i),capacity,{name:daily_visits(records[name]) for name in names}


def evaluate(raw,postfile,challengefile,out):
    bank=load(postfile);direct=load(challengefile);dip=upstream_dip(raw)
    rows=[]
    for line,group,cap,series in dataset(raw):
        for name,(t,y) in series.items():
            for origin in t[3:]:
                p=epoch_growth(t,y,origin,0.,dip)
                if not p:continue
                peers=[]; extra=[]
                for other,(tt,yy) in series.items():
                    if other==name:continue
                    observed=epoch_growth(tt,yy,origin,0.,dip)
                    if observed:
                        peers.append(observed);extra.append(sparse_rates(tt,yy,origin,cap))
                state=joined(p,peers)
                rates=sparse_rates(t,y,origin,cap)
                for h in (24,48):
                    idx=endpoint(t,origin,h)
                    if idx is None:continue
                    b=bank[str(h)]
                    pred={k:float(v[0]) for k,v in baselines([state],h).items()}
                    for k,v in b["models"].items():pred[k]=float(project(v,[state],h)[0])
                    pred["chosen"]=pred[b["selected"]]
                    for k,v in direct[str(h)].items():pred[k]=float(predict_direct(v["model"],[state])[0])
                    for k in ("median3","last3"):
                        pred[k]=rates[k]*h/24
                        pred["p_"+k]=.5*(rates[k]+np.median([v[k] for v in extra]))*h/24 if extra else pred[k]
                    pred["source_capacity"]=rates["capacity"+str(h)]
                    # Generation 2 occupies the same physical well as generation 1.
                    physical=name.rsplit(".g",1)[0]
                    rows.append(dict(screen=line,plate=line,line=line,well=physical,drug=group,dose=1,series=name,
                                     day=physical,horizon=h,elapsed=float(t[idx]-origin),origin=float(origin),
                                     y=float(np.log2(y[idx]/y[t==origin][0])),p=pred))
    summaries={}
    for line in ("kcl22","k562"):
        for h in (24,48):
            panel=[r for r in rows if r["line"]==line and r["horizon"]==h]
            if panel:
                metrics=stats(panel,{k:[r["p"][k] for r in panel] for k in panel[0]["p"]})
                metrics["elapsed_range"]=[min(r["elapsed"] for r in panel),max(r["elapsed"] for r in panel)]
                summaries[f"{line}_{h}"]=metrics
    save(out,dict(scores=summaries,forecasts=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","postfile","challengefile","out"):parser.add_argument(k,type=Path)
    a=parser.parse_args();evaluate(a.raw,a.postfile,a.challengefile,a.out)
