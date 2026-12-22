"""Forward-time and independent-tissue tests for the selected growth forecasts."""
import argparse
import gzip
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from statistics import mean

import numpy as np

from min_count_residual import density,load_panels
from multiculture_count_adaptive import COMPONENTS,components,panel
from multiculture_count_combination import forecast,logfold,run_block,source_curves
from multiculture_count_model import TRAIN,summaries
from multiculture_count_source import write


def ctc_curves(source):
    curves={}
    for name,movie in source["movies"].items():
        visible=[set() for _ in range(92)]
        marker=[set() for _ in range(92)]
        for ident,begin,end,_ in movie["table"]:
            for t in range(begin,end+1):visible[t].add(ident)
        for ident,t,*_ in movie["features"]:marker[t].add(ident)
        if marker!=visible:raise ValueError("Gold marker IDs and lineage spans disagree")
        curves[(name,name)]=[{j/2:len(c) for j,c in enumerate(visible)}]
    return curves


def external_ctc(wells,transfer):
    rows=[]
    for (g,well),sites in wells.items():
        other=[s for (group,_),s in wells.items() if group!=g]
        for h in (8,14,20,26,32,38):
            p=components(sites,other,h)
            v=np.array([p[m] for m in COMPONENTS])
            for name,w in transfer.items():p["weights_from_"+name]=float(np.asarray(w)@v)
            rows.append(dict(group=g,well=well,hour=h,origin=sum(s[h] for s in sites),
                             truth=sum(s[h+6] for s in sites),predictions=p))
    return summaries(rows)


def combinations(source):
    curves,fields=source_curves(source)
    output={}
    for arm,plates in curves.items():
        factors=arm.split("_")
        if len(factors)<2:continue
        rows=[]
        for held,curve in plates.items():
            donors={key:[traj for p,traj in ws.items() if run_block(p)!=run_block(held)] for key,ws in curves.items()}
            permitted=[key for key in curves if key=="PBS" or set(key.split("_"))<set(factors)]
            for h in (8.5,14.5,18.):
                pred=forecast(curve,donors,factors,h)
                scores={};folds={}
                for key in permitted:
                    scores[key]=sum((logfold(curve,a,a+2)-mean(logfold(w,a,a+2) for w in donors[key]))**2 for a in (h-6,h-4,h-2))
                    folds[key]=mean(logfold(w,h,h+6) for w in donors[key])
                c=.5*len(curve[h]);n=sum(curve[h])
                pred["closest_prior_subset"]=max(0.,(n+c)*exp(folds[min(scores,key=scores.get)])-c)
                pred["equal_subsets"]=max(0.,(n+c)*exp(mean(folds.values()))-c)
                pred["same_condition_ratio"]=max(0.,(n+c)*exp(mean(logfold(w,h,h+6) for w in donors[arm]))-c)
                pred["same_condition_density"]=sum(density([(d[h],d[h+6]) for d in donors[arm]],curve[h],0))
                rows.append(dict(group=held,well=fields[arm][held][0]["well"],hour=h,origin=n,
                                 truth=sum(curve[h+6]),predictions=pred))
        output[arm]=summaries(rows)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("growth","mclean","ctc","adaptive","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    def load(path):
        with gzip.open(path) as f:return json.load(f)
    clemson={(k,k):v for k,v in load_panels(load(a.growth))["Clemson"].items()}
    transfer=load(a.adaptive)["transfer_weights"]
    extra={"weights_from_"+k:np.array(v) for k,v in transfer.items() if k!="Clemson"}
    rows=panel(clemson,(54,60,66,72,78,84,90),TRAIN,extra)
    out=dict(clemson_late=summaries(rows),ctc_independent=external_ctc(ctc_curves(load(a.ctc)),transfer),
             combinations=combinations(load(a.mclean)),source_sha256={path.name:sha256(path.read_bytes()).hexdigest()
             for path in (a.growth,a.mclean,a.ctc,a.adaptive)})
    write(a.out,out)
