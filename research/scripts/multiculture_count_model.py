"""Test count-dependent observation noise and transferred growth residuals across laboratories."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from math import exp,log,log2
from pathlib import Path
from statistics import mean

from min_count_residual import density,forecast as references,load_panels
from multiculture_count_source import write

NEW=(8,14,20,26,32,38,44)
HISTORIC=(9,15,21,27,33,39,45)
TRAIN=tuple(sorted((*HISTORIC,6,12,18,24,30,36,42)))
TAU=log(1.1)


def noise_weight(previous,current,n_sites):
    allowance=.5*n_sites
    v0=1/(previous+allowance)
    v1=1/(current+allowance)
    return max(-.5,min(.5,(TAU**2-v1)/(TAU**2+v0+v1)))


def smooth_count(sites,hour,advance):
    # Use seven actual hourly counts, summing the relevant fields before fitting.
    # The regression is centered at the middle of the observable interval.
    allowance=.5*len(sites)
    y=[log(sum(site[h] for site in sites)+allowance) for h in range(hour-6,hour+1)]
    slope=sum((j-3)*v for j,v in enumerate(y))/28
    return max(0.,exp(mean(y)+(3+advance)*slope)-allowance)


def correction(sites,others,h):
    donor=[[[s[t] for s in fields] for t in (h-6,h,h+6)] for fields in others]
    prev=[s[h-6] for s in sites];now=[s[h] for s in sites]
    prior=sum(density(donor,prev,0))
    projected=references(prev,now,donor)
    allowance=.5*len(sites)
    innovation=log((sum(now)+allowance)/(prior+allowance))
    return projected,innovation,allowance


def apply_residual(base,innovation,allowance,slope):
    return max(0.,(base+allowance)*exp(slope*innovation)-allowance)


def trained(wells,clocks):
    residuals=defaultdict(list)
    for (group,well),sites in wells.items():
        other=[v for (g,_),v in wells.items() if g!=group]
        if not other:continue
        for h in clocks:
            base,innovation,c=correction(sites,other,h)
            error=log((sum(s[h+6] for s in sites)+c)/(base["density"]+c))
            residuals[group,h].append((innovation*error,innovation**2))
    if not residuals:raise ValueError("Need at least two independent donor groups to fit residuals")
    cov=mean(mean(x[0] for x in rows) for rows in residuals.values())
    var=mean(mean(x[1] for x in rows) for rows in residuals.values())
    return max(-1.,min(1.,cov/(var+.05**2)))


def predict_panel(wells,clocks,training,external):
    output={}
    for group in sorted({k[0] for k in wells}):
        other={k:v for k,v in wells.items() if k[0]!=group}
        slope=trained(other,training)
        for (g,well),sites in wells.items():
            if g!=group:continue
            rows={}
            for h in clocks:
                p,innovation,c=correction(sites,other.values(),h)
                model_weight=noise_weight(sum(s[h-6] for s in sites),sum(s[h] for s in sites),len(sites))
                for name,w in {"signed_noise":model_weight,"positive_noise":max(0.,model_weight),
                               "negative_half":-.5,"learned_signed":slope,**external}.items():
                    p[name]=apply_residual(p["density"],innovation,c,w)
                p["smooth_prefix"]=smooth_count(sites,h,6)
                current=[smooth_count([s],h,0) for s in sites]
                templates=[[[smooth_count([s],t,0) for s in v] for t in (h,h+6)] for v in other.values()]
                p["smooth_density"]=sum(density(templates,current,0))
                rows[h]=p
            output[g+"/"+well]=rows
    return output


def source_panels(growth,mclean):
    initial=load_panels(growth)
    panels={lab:{(k,k):v for k,v in ws.items()} for lab,ws in initial.items()}
    for row in mclean["fields"]:
        panel=panels.setdefault("McLean_"+row["treatment"],{})
        panel.setdefault((row["plate"],row["well"]),[]).append(dict(zip(mclean["hours"],row["counts"])))
    return panels


def metric(rows):
    methods=rows[0]["predictions"]
    out={}
    for method in methods:
        errors=[r["predictions"][method]-r["truth"] for r in rows]
        rel=[abs(e)/r["truth"] for r,e in zip(rows,errors) if r["truth"]>0]
        out[method]={"mae":mean(map(abs,errors)),"log2_mae":mean(abs(log2((r["predictions"][method]+.5)/(r["truth"]+.5))) for r in rows),
                     "mape_nonzero":100*mean(rel) if rel else None,"bias":mean(errors)}
    return out


def summaries(rows):
    groups=sorted({r["group"] for r in rows})
    by_group={g:metric([r for r in rows if r["group"]==g]) for g in groups}
    # All data panels contain one physical well per acquisition group within
    # condition. Average group metrics to keep one weight per held acquisition.
    average={}
    for method,measures in by_group[groups[0]].items():
        average[method]={}
        for key in measures:
            valid=[v[method][key] for v in by_group.values() if v[method][key] is not None]
            average[method][key]=mean(valid) if valid else None
    return dict(overall=average,by_group=by_group,windows=len(rows),zero=sum(r["truth"]==0 for r in rows),rows=rows)


def fold_from_source(wells,h):
    if not all(h in s and h+6 in s for v in wells.values() for s in v):return None
    folds=defaultdict(list)
    for (group,_),sites in wells.items():
        c=.5*len(sites)
        folds[group].append(log((sum(s[h+6] for s in sites)+c)/(sum(s[h] for s in sites)+c)))
    return exp(mean(mean(v) for v in folds.values()))


def benchmark(panels):
    train={lab:[h for h in TRAIN if all(h+6 in s for v in wells.values() for s in v)] for lab,wells in panels.items()}
    external_slopes={lab:trained(wells,train[lab]) for lab,wells in panels.items()}
    out={}
    for lab,wells in panels.items():
        cut=lambda seq:[h for h in seq if all(h+6 in s for v in wells.values() for s in v)]
        clocks={"primary":cut(NEW),"historical":cut((6,12,18) if lab.startswith("McLean") else HISTORIC)}
        external={name:external_slopes[name] for name in ("Min","Clemson","McLean_EGF","McLean_PBS")
                  if name.split("_")[0]!=lab.split("_")[0]}
        forecasts=predict_panel(wells,sorted(set(clocks["primary"]+clocks["historical"])),train[lab],
                                {"trained_on_"+k:v for k,v in external.items()})
        panel_scores={}
        for key,grid in clocks.items():
            rows=[];external_only=defaultdict(list)
            for (group,well),sites in sorted(wells.items()):
                for h in grid:
                    target=sum(s[h+6] for s in sites)
                    origin=sum(s[h] for s in sites)
                    record=dict(group=group,well=well,hour=h,origin=origin,truth=target)
                    pred=forecasts[group+"/"+well][h]
                    rows.append(dict(**record,predictions=pred))
                    for source in external:
                        fold=fold_from_source(panels[source],h)
                        if fold is not None:
                            c=.5*len(sites)
                            ext=max(0.,(origin+c)*fold-c)
                            external_only[source].append(dict(**record,predictions=dict(external_fold=ext,smooth_prefix=pred["smooth_prefix"],local_density=pred["density"])))
            panel_scores[key]=summaries(rows)
            panel_scores[key]["external_only"]={k:{a:v for a,v in summaries(x).items() if a!="rows"} for k,x in external_only.items()}
        out[lab]=panel_scores
    return dict(slopes=external_slopes,upper_slope=1,ridge=.05,tau=TAU,panels=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("growth","mclean","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    def load(path):
        with gzip.open(path) as f:return json.load(f)
    record=benchmark(source_panels(load(a.growth),load(a.mclean)))
    record["source_sha256"]={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.growth,a.mclean)}
    write(a.out,record)
