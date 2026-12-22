"""Predict the growth of an unobserved ligand combination from its measured component responses."""
import argparse
from collections import defaultdict
from itertools import combinations
import gzip
from hashlib import sha256
import json
from math import exp,log
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize

from min_count_residual import density
from multiculture_count_model import summaries
from multiculture_count_source import write

GRIDS={"primary":(6.5,12.5,17.5),"secondary":(7.5,11.5,16.5)}


def logfold(curve,start,end):
    a,b=curve[start],curve[end]
    if not a or len(a)!=len(b) or any(n<0 or not np.isfinite(n) for n in (*a,*b)):
        raise ValueError("Invalid or unmatched field counts")
    c=.5*len(a)
    return log((sum(b)+c)/(sum(a)+c))


def factor_forecasts(factors,rates):
    control=rates["PBS"]
    single=[rates[f] for f in factors]
    others=[f for f in factors if f!="TGFB"]
    independent=control+sum(r-control for r in single)
    out={"PBS":control,"largest_single":max(single),"mean_single":mean(single),"independent":independent,
         "mitogen_dominance":max(rates[f] for f in others)+(rates["TGFB"]-control if "TGFB" in factors else 0)}
    for f in factors:out["copy_"+f]=rates[f]
    if len(factors)==3:
        pairs=["_".join(k) for k in combinations(factors,2)]
        for key in pairs:out["copy_"+key]=rates[key]
        out["mean_pair"]=mean(rates[key] for key in pairs)
        out["pairwise_log"]=sum(rates[key] for key in pairs)-sum(single)+control
    return out


def mixture(past,observed,future):
    x=np.asarray(past)
    prior=np.ones(x.shape[1])/x.shape[1]
    def objective(w):
        err=x@w-observed
        return np.mean(err**2)+.01**2*np.sum((w-prior)**2),2*x.T@err/len(x)+2*.01**2*(w-prior)
    solution=minimize(objective,prior,jac=True,method="SLSQP",constraints=[dict(type="eq",fun=lambda w:w.sum()-1,
                    jac=lambda w:np.ones(w.shape))],bounds=[(0,1)]*len(prior),options={"ftol":1e-13,"maxiter":200})
    if not solution.success:raise ValueError(solution.message)
    return float(solution.x@future)


def forecast(held,donors,factors,h):
    # Construct every reference from proper subsets only. Passing the held
    # combination among the donor curves cannot supply any feature or fit.
    arms=["PBS",*factors]
    expanded=arms+["_".join(p) for p in combinations(factors,2)] if len(factors)==3 else arms
    def rates(start,end):
        return {arm:mean(logfold(c,start,end) for c in donors[arm]) for arm in expanded}
    actual=logfold(held,h-6,h)
    old=factor_forecasts(factors,rates(h-6,h))
    after=rates(h,h+6)
    direct=factor_forecasts(factors,after)
    for name in ("largest_single","independent",*(["copy_EGF"] if "EGF" in factors else [])):
        direct[name+"_half_residual"]=direct[name]+.5*(actual-old[name])
    periods=[(h-6,h-4),(h-4,h-2),(h-2,h)]
    history=[rates(a,b) for a,b in periods]
    observed=np.array([logfold(held,a,b) for a,b in periods])
    for name,basis in (("single_curve_mixture",arms),("subset_curve_mixture",expanded)):
        projected=mixture([[row[k] for k in basis] for row in history],observed,[after[k] for k in basis])
        direct[name]=projected
        direct[name+"_and_independent"]=.5*(projected+direct["independent_half_residual"])
    c=.5*len(held[h]);n=sum(held[h])
    predictions={name:max(0.,(n+c)*exp(fold)-c) for name,fold in direct.items()}
    predictions["persistence"]=n
    predictions["recent_linear"]=max(0.,2*n-sum(held[h-6]))
    predictions["recent_exponential"]=max(0.,(n+c)*exp(actual)-c)
    return predictions


def run_block(plate):
    parts=plate.split("_")
    if len(parts)!=6 or parts[:3]!=["LI","I","L"] or len(parts[3])!=3 or not all(part.isdigit() for part in parts[3:]):
        raise ValueError("Unrecognized McLean acquisition block")
    return parts[3]


def source_curves(source):
    wells=defaultdict(lambda:defaultdict(list))
    for field in source["fields"]:
        wells[field["treatment"]][field["plate"]].append(field)
    by_arm={}
    for arm,plates in wells.items():
        by_arm[arm]={}
        for plate,rows in plates.items():
            if len({r["well"] for r in rows})!=1 or len(rows)!=4:raise ValueError("Expected one four-field well per treatment and plate")
            by_arm[arm][plate]={h:[r["counts"][j] for r in sorted(rows,key=lambda r:r["field"])] for j,h in enumerate(source["hours"])}
    return by_arm,wells


def benchmark(source):
    by_arm,wells=source_curves(source)
    output={}
    for arm,plates in by_arm.items():
        factors=arm.split("_")
        if len(factors)<2:continue
        output[arm]={}
        for grid,clocks in GRIDS.items():
            rows=[]
            for held,curve in plates.items():
                donors={key:[traj for p,traj in ws.items() if run_block(p)!=run_block(held)] for key,ws in by_arm.items()}
                for h in clocks:
                    pred=forecast(curve,donors,factors,h)
                    matched=[(traj[h],traj[h+6]) for traj in donors[arm]]
                    pred["same_condition_density"]=sum(density(matched,curve[h],0))
                    pred["same_condition_ratio"]=(sum(curve[h])+2)*exp(mean(logfold(d,h,h+6) for d in donors[arm]))-2
                    rows.append(dict(group=held,well=next(iter(wells[arm][held]))["well"],hour=h,
                                     origin=sum(curve[h]),truth=sum(curve[h+6]),predictions=pred))
            output[arm][grid]=summaries(rows)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    with gzip.open(a.source) as f:out=benchmark(json.load(f))
    write(a.out,dict(conditions=out,source_sha256=sha256(a.source.read_bytes()).hexdigest()))
