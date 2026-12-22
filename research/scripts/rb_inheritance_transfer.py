"""Train a native maternal RB inheritance readout and test division in a different lab."""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from lineage_clock import load, save
from rb_inheritance_native import inherited_signal
from rb_lineage_division import coefficients
from sister_clock_transfer import FIELDS, field_view, graph_landmarks

MODELS=("constant","age","age_known","age_mother","age_mother_interaction","RB_delayed","RB_immediate","mother_and_RB")


def design(rows,model,curves):
    age=np.array([r["age"] for r in rows],float)
    cols=[np.ones(len(rows))]
    if model!="constant":
        cols.extend([age/12,np.maximum(0,age-12)/12,np.maximum(0,age-24)/12])
    if model not in ("age","constant"):
        cols.append([float(r["mother_hours"] is not None) for r in rows])
    if model in ("age_mother","age_mother_interaction","mother_and_RB"):
        maternal=np.array([(np.clip(r["mother_hours"],4,48)-20)/12 if r["mother_hours"] is not None else 0. for r in rows])
        cols.append(maternal)
        if model=="age_mother_interaction":
            cols.extend([maternal*(age-18)/12,maternal*np.abs(maternal)])
    if "RB" in model:
        @lru_cache(maxsize=None)
        def signal(m,a):
            return inherited_signal(curves,20. if m is None else m,a,model!="RB_immediate")
        cols.append([signal(r["mother_hours"],r["age"]) for r in rows])
    return np.column_stack(cols)


def equal_weights(rows):
    fields=np.array([r["field"] for r in rows])
    _,idx,counts=np.unique(fields,return_inverse=True,return_counts=True)
    return len(rows)/(len(counts)*counts[idx])


def empirical(donor,recipient):
    weight=equal_weights(donor)
    # Collapse identical donor coordinates. Kernel sums and exact field weights
    # then remain unchanged, including the two-observation prevalence prior.
    groups=defaultdict(lambda:np.zeros(2))
    def point(row):
        mother=row["mother_hours"]
        return row["age"],int(mother is not None),float(np.clip(mother,4,48)) if mother is not None else 20.
    for r,w in zip(donor,weight):
        groups[point(r)]+=np.array([w,w*r["split"]])
    coordinates=np.array(list(groups))
    totals,positive=np.array(list(groups.values())).T
    prior=positive.sum()/totals.sum()
    predictions={}
    for method in ("empirical_age","empirical_age_mother"):
        @lru_cache(maxsize=None)
        def estimate(age,known,mother):
            distance=((coordinates[:,0]-age)/3)**2
            if method=="empirical_age_mother":
                distance=distance+((coordinates[:,1]-known)/.7)**2+((coordinates[:,2]-mother)/6)**2
            kernel=np.exp(-.5*distance)
            return float((kernel@positive+2*prior)/(kernel@totals+2))
        predictions[method]=np.array([estimate(*point(r)) for r in recipient])
    return predictions


def clemson(rows):
    return [{"age":r["age"],"id":r["id"],"family":r["id"],"field":r["field"],"resolved":r["resolved"],
             "split":r["split"],"mother_hours":20.+12*r["mother_lifetime_scaled"] if r["mother_known"] else None}
            for r in rows]


def compact(row):
    return {k:row[k] for k in ("age","mother_hours","split","field")}


def fit(rows,curves):
    y=np.array([r["split"] for r in rows],float)
    w=equal_weights(rows)
    return {"coefficients":{name:coefficients(design(rows,name,curves),y,w,"RB" in name) for name in MODELS},
            "donors":[compact(r) for r in rows]}


def freeze(source,raw,results,curves):
    metadata=load(results/"lfct_healthy_acquisition_clocks.json.gz")
    if source=="Clemson":
        rows=clemson([r for f in FIELDS for r in graph_landmarks(f,*field_view(raw,f,metadata,192),0,192)])
    else:
        rows=[r for p in sorted(raw.glob("cellinfo_*.json.gz")) for r in load(p)["rows"]]
    if not rows: raise ValueError("No donor landmarks")
    locked=fit(rows,curves)
    locked.update(source=source,fields=sorted({r["field"] for r in rows}))
    return locked


def metrics(y,prob):
    pos=int(np.sum(y))
    neg=len(y)-pos
    auc=(sum(rankdata(prob)[y])-(pos*(pos+1))/2)/(pos*neg) if pos and neg else None
    return {"brier":float(np.mean((y-prob)**2)),"auc":float(auc) if auc is not None else None,
            "predicted":float(np.mean(prob))}


def paired_families(rows,y,ps,base,candidate):
    group=defaultdict(lambda:defaultdict(list))
    gain=(ps[base]-y)**2-(ps[candidate]-y)**2
    for r,diff in zip(rows,gain):
        group[r["field"]][r["family"]].append(diff)
    samples=[]
    for i,(_,families) in enumerate(sorted(group.items())):
        totals=np.array([sum(v) for v in families.values()])
        sizes=np.array([len(v) for v in families.values()])
        rng=np.random.default_rng(43533+i)
        draws=[]
        for _ in range(20):
            ix=rng.integers(len(sizes),size=(50,len(sizes)))
            draws.extend(totals[ix].sum(1)/sizes[ix].sum(1))
        samples.append(draws)
    return np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist()


def evaluate(rows,frozen,curves,bootstrap):
    if not rows:
        raise ValueError("No eligible receiving landmarks")
    predictions=empirical(frozen["donors"],rows)
    predictions.update({k:expit(design(rows,k,curves)@beta) for k,beta in frozen["coefficients"].items()})
    y=np.array([r["split"] for r in rows],bool)
    fields=np.array([r["field"] for r in rows])
    output={}
    groups={"all":np.ones(len(rows),bool),"known_mother":[r["mother_hours"] is not None for r in rows],
            "resolved":[r["resolved"] for r in rows]}
    if any(r.get("checked") for r in rows):
        groups["author_checked"]=[r.get("checked",False) for r in rows]
    for key,eligible in groups.items():
        by_field={}
        for field in np.unique(fields):
            mask=(fields==field)&eligible
            if mask.any():
                by_field[field]={"visits":int(mask.sum()),"events":int(y[mask].sum()),
                                 "methods":{k:metrics(y[mask],v[mask]) for k,v in predictions.items()}}
        averages={k:{} for k in predictions}
        for k in averages:
            for m in ("brier","auc","predicted"):
                available=[g["methods"][k][m] for g in by_field.values() if g["methods"][k][m] is not None]
                averages[k][m]=float(np.mean(available)) if available else None
        subset=[r for r,e in zip(rows,eligible) if e]
        output[key]={"fields":by_field,"mean":averages,"cells":len({r["id"] for r in subset}),
                     "events":sum(int(r["split"]) for r in subset),"visits":len(subset)}
    if bootstrap:
        output["within_field_family_gain_intervals"]={k:paired_families(rows,y,predictions,k,"RB_delayed")
                                                      for k in ("age","age_known","age_mother_interaction","empirical_age_mother")}
    return output


def score(source,folder,results,curves,frozen):
    if frozen["source"]!=source:raise ValueError("Incorrect training group")
    if source=="Min":
        rows=clemson(load(results/"sister_clock_clemson.json.gz")["rows"])
        # Original Clemson ledger identifies each cell. Use the independent
        # physical wells for sensitivity rather than treating daughters as families.
        return {"Clemson":evaluate(rows,frozen,curves,False)}
    by_file={p.name.split(".")[0]:load(p)["rows"] for p in sorted(folder.glob("*.json.gz")) if p.name.startswith(("IMT_","cellinfo_"))}
    output={"all_tracked_Min":evaluate([r for k,v in by_file.items() if k.startswith("cellinfo_") for r in v],frozen,curves,True)}
    for k,rows in by_file.items():
        if k.startswith("IMT_"):
            output[k]=evaluate(rows,frozen,curves,True)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score"))
    p.add_argument("donor",choices=("Min","Clemson"))
    for name in ("raw","results","native","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--fit",type=Path);p.add_argument("--sha256")
    a=p.parse_args()
    native=load(a.native)
    if a.stage=="freeze":
        payload=freeze(a.donor,a.raw,a.results,native)
        payload["native_sha256"]=sha256(a.native.read_bytes()).hexdigest()
    else:
        if a.fit is None or sha256(a.fit.read_bytes()).hexdigest()!=a.sha256:
            p.error("Supply the correct frozen source fit and checksum")
        locked=load(a.fit)
        if locked["native_sha256"]!=sha256(a.native.read_bytes()).hexdigest():
            p.error("Native trajectory differs from the training input")
        payload=score(a.donor,a.raw,a.results,native,locked)
        payload["fit_sha256"]=a.sha256
    save(a.output,payload)
