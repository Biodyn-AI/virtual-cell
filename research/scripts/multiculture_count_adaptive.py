"""Fit forecast combinations using completed reference acquisitions and past visible counts."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import exp,log
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from min_count_residual import density
from multiculture_count_model import TRAIN,apply_residual,correction,noise_weight,smooth_count,source_panels,summaries
from multiculture_count_source import write

COMPONENTS=("density","half_recent_residual","negative_half","plain_peers","persistence","density_linear_mean","smooth_density","trajectory_peers")
CLOCKS={"first":(7,13,19,25,31,37,43),"second":(10,16,22,28,34,40,46)}


def trajectory(sites,others,h):
    def features(site):
        n=site[h]+.5
        return [log(n),*[log((site[h-gap]+.5)/n) for gap in (6,4,2)]]
    reference=[s for well in others for s in well]
    features_ref=np.array([features(s) for s in reference])
    levels=features_ref[:,0]
    rate=np.array([log((s[h+6]+.5)/(s[h]+.5)) for s in reference])
    # The density penalty uses the log2 scale of the original field forecast.
    slope=np.mean((levels-levels.mean())*(rate-rate.mean()))/(levels.var()+(.25*log(2))**2)
    scale=np.maximum(features_ref.var(0),np.array([.25,.05,.05,.05])**2)
    totals=[]
    for site in sites:
        vec=features(site)
        noise=1/(site[h]+.5)+np.exp(-levels)
        distance=np.square(features_ref-vec)/(scale+noise[:,None])
        kernel=np.exp(-.5*(distance[:,0]+distance[:,1:].mean(1)))
        kernel+=2/len(reference)
        fold=float(np.average(rate+slope*(vec[0]-levels),weights=kernel))
        totals.append(max(0.,(site[h]+.5)*exp(fold)-.5))
    return sum(totals)


def components(sites,others,h):
    p,innovation,c=correction(sites,others,h)
    p["negative_half"]=apply_residual(p["density"],innovation,c,-.5)
    weight=noise_weight(sum(s[h-6] for s in sites),sum(s[h] for s in sites),len(sites))
    p["signed_noise"]=apply_residual(p["density"],innovation,c,weight)
    smooth=[[[smooth_count([s],clock,0) for s in group] for clock in (h,h+6)] for group in others]
    p["smooth_density"]=sum(density(smooth,[smooth_count([s],h,0) for s in sites],0))
    p["smooth_prefix"]=smooth_count(sites,h,6)
    p["trajectory_peers"]=trajectory(sites,others,h)
    return p


def errors(sites,h,estimates):
    denom=sum(s[h] for s in sites)+.5*len(sites)
    actual=sum(s[h+6] for s in sites)
    return np.array([(estimates[name]-actual)/denom for name in COMPONENTS])


def donor_gram(wells,clocks):
    by_group=defaultdict(list)
    for (g,_),sites in wells.items():
        others=[fields for (k,_),fields in wells.items() if k!=g]
        if not others:raise ValueError("Two reference acquisition groups required")
        for h in clocks:
            err=errors(sites,h,components(sites,others,h))
            by_group[g].append(np.outer(err,err))
    return np.mean([np.mean(mats,axis=0) for mats in by_group.values()],axis=0)


def weights(gram):
    n=len(gram)
    uniform=np.full(n,1/n)
    scale=np.trace(gram)/n
    if scale<=1e-20:return uniform
    g=gram/scale
    def objective(w):
        delta=w-uniform
        return .5*w@g@w+.025*delta@delta,g@w+.05*delta
    problem=minimize(objective,uniform,jac=True,method="SLSQP",bounds=[(0.,1.)]*n,
                     constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones(n))],
                     options={"maxiter":200,"ftol":1e-12})
    if not problem.success:raise ValueError(problem.message)
    return np.maximum(0.,problem.x)/np.maximum(0.,problem.x).sum()


def panel(wells,clocks,training,external_weights):
    rows=[]
    for group in sorted({k[0] for k in wells}):
        other={k:v for k,v in wells.items() if k[0]!=group}
        gram=donor_gram(other,training)
        w=weights(gram)
        for (g,well),sites in sorted(wells.items()):
            if group!=g:continue
            cache={}
            def estimate(h):
                if h not in cache:cache[h]=components(sites,list(other.values()),h)
                return cache[h]
            for h in clocks:
                p=dict(estimate(h))
                vec=np.array([p[k] for k in COMPONENTS])
                p["uniform"]=float(vec.mean())
                p["best_donor_component"]=float(vec[np.argmin(gram.diagonal())])
                hist=[errors(sites,past,estimate(past)) for past in range(h-6,5,-6)]
                observed=np.mean([np.outer(e,e) for e in hist],axis=0) if hist else gram
                models={"donor_fit":w,"past_fit":weights(observed),"donor_and_past_fit":weights((gram+observed)/2),**external_weights}
                p.update({name:float(v@vec) for name,v in models.items()})
                rows.append(dict(group=g,well=well,hour=h,origin=sum(s[h] for s in sites),truth=sum(s[h+6] for s in sites),
                                 predictions=p,donor_weights=w.tolist()))
    return rows


def benchmark(panels):
    def eligible(wells,clocks):
        return [h for h in clocks if all(h+6 in s for fields in wells.values() for s in fields)]
    training={lab:eligible(wells,TRAIN) for lab,wells in panels.items()}
    complete={name:weights(donor_gram(panels[name],training[name])) for name in ("Min","Clemson","McLean_EGF","McLean_PBS")}
    result={}
    for lab,wells in panels.items():
        models={"weights_from_"+name:w for name,w in complete.items() if name.split("_")[0]!=lab.split("_")[0]}
        grids={k:eligible(wells,v) for k,v in CLOCKS.items()}
        rows=panel(wells,sorted(set(grids["first"]+grids["second"])),training[lab],models)
        result[lab]={k:summaries([r for r in rows if r["hour"] in grid]) for k,grid in grids.items()}
    return dict(components=COMPONENTS,transfer_weights={n:w.tolist() for n,w in complete.items()},panels=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("growth","mclean","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    def load(path):
        with gzip.open(path) as f:return json.load(f)
    out=benchmark(source_panels(load(a.growth),load(a.mclean)))
    out["source_sha256"]={path.name:sha256(path.read_bytes()).hexdigest() for path in (a.growth,a.mclean)}
    write(a.out,out)
