"""Predict fibroblast RNA using independent tissue references and the receiving asynchronous baseline."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import warnings

import numpy as np

from phase_clock_transfer import write_json
from reentry_expression import GRID, SENTINELS, FAN_HOURS, digest, interpolate, read_json, synthesis
from score_reentry_expression import geo_table, observed, summarize


def stock_mixture(folds, active):
    return np.log2(1 + (2.**np.asarray(folds)[:,None]-1.)*np.asarray(active)[None,:])


def anchor_projection(hours, array, model):
    eligible=np.flatnonzero(hours<=12)
    x,y=model[:,eligible],array[:,eligible]
    later=np.flatnonzero(hours>12)
    last=y[:,-1,None]
    diff=model[:,later]-x[:,-1,None]
    scale=np.clip((np.sum(x*y,axis=1)+.5)/(np.sum(x*x,axis=1)+.5),0,3.)
    return {"anchored":last+diff,"rescaled":last+scale[:,None]*diff}


def receiver(raw, name, cutoff=None, last_hour=24., excluded=("PTGS2", "ACTN1")):
    giotti=name=="Giotti"
    if giotti:
        platform="GPL11532.annot.gz"
        archive="dermal-GSE104616_series_matrix.txt.gz"
    else:
        platform="GPL3279.annot.gz"
        archive="iyer-GSE3901_series_matrix.txt.gz"
    mapping={r["ID"]:r["Gene symbol"] for r in geo_table(raw/platform)
             if r["Gene symbol"] and not re.search(r"[/|; ]",r["Gene symbol"])}
    outputs=defaultdict(lambda:defaultdict(list))
    with gzip.open(raw/archive,"rt",errors="replace") as f:
        rows=csv.reader(f,delimiter="\t")
        for row in rows:
            if not row:
                continue
            if row[0]=="!Sample_title":
                titles=row[1:]
            if row[0]=="!series_matrix_table_begin":
                break
        if len(next(rows))-1!=len(titles):
            raise ValueError("Time course header mismatch")
        columns=defaultdict(lambda:defaultdict(list))
        for i,title in enumerate(titles,1):
            if giotti:
                m=re.fullmatch(r"NHDF, (unsynch|(\d+) h)_Rep\d+ \(set1\)",title)
                if not m:
                    raise ValueError(title)
                group,h="Giotti",(-1. if m[1]=="unsynch" else float(m[2]))
            else:
                m=re.fullmatch(r"Human (2091|WI-38) fibroblasts, (EGF|PDGF|FGF|Serum) treatment, ([\d.]+)hr, replicate [123]",title)
                if not m:
                    raise ValueError(title)
                group,h=m[1]+"_"+m[2],float(m[3])
            if (cutoff is None or h<=cutoff) and h<=last_hour:
                columns[group][h].append(i)
        for row in rows:
            if not row or row[0].startswith("!"):
                break
            gene=mapping.get(row[0])
            if gene is None or gene in excluded:
                continue
            for group,visits in columns.items():
                vals=[]
                for h in sorted(visits):
                    v=[float(row[j]) for j in visits[h] if row[j].strip().lower() not in ("","na","null","nan")]
                    if giotti:
                        # The deposited positive RMA intensities are on the linear
                        # scale (zero-hour median 82.6 and 99th percentile 3341).
                        if any(x <= 0 for x in v):
                            raise ValueError("Nonpositive Giotti intensity")
                        v = np.log2(v)
                    # Take at least two of the three biological Gu arrays.
                    vals.append(float(np.mean(v)) if len(v)>=(1 if giotti else 2) else np.nan)
                outputs[group][gene].append(vals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return {k:(np.array(sorted(columns[k])),{g:np.nanmedian(v,axis=0) for g,v in gs.items()})
                for k,gs in outputs.items()}


def train(raw, model):
    gset=set(model["genes"])
    cx,chang=observed(raw,"Chang",24.,gset)
    wx,waters=observed(raw,"Waters",24.,gset)
    ref=sorted(g for g in gset&chang.keys()&waters.keys() if np.isfinite(chang[g]).all() and np.isfinite(waters[g]).all())
    position={g:i for i,g in enumerate(model["genes"])}
    pars=model["fits"]["entry"]
    X=np.array(pars["basis"]); offset=np.array(pars["initial"])
    raw_donors={"Chang":(cx,np.array([chang[g] for g in ref])),"Waters":(wx,np.array([waters[g] for g in ref])),
                "Fan":(np.array(FAN_HOURS),np.array(model["donor_log2"])[[position[g] for g in ref]])}
    curves={}
    for donor,(t,values) in raw_donors.items():
        ix=(t*4).astype(int)
        w=synthesis(X[ix],2.**values.T-offset[ix,None],.1)
        curves[donor+"_fit"]=np.log2(np.maximum(1.e-10,w.T@X.T+offset))
        curves[donor]=np.stack([np.interp(GRID,t,r) for r in values])
    return ref,curves


def donor_methods(curves, stimulus):
    base=[curves[name] for name in ("Fan","Chang","Waters")]
    f,c,w=base
    ref=c if stimulus=="Serum" else w
    ft,ct,wt=[curves[n+"_fit"] for n in ("Fan","Chang","Waters")]
    if stimulus in ("FGF","PDGF"):
        matched=.5*(w+c)
        kinetic=(ft+1.5*ct+1.5*wt)/4.
    else:
        matched=ref
        kinetic=(ft+2*(ct if stimulus=="Serum" else wt)+(wt if stimulus=="Serum" else ct))/4.
    return {**curves,"constant":np.zeros_like(f),"matched":matched,"half_matched":.5*matched,
            "chang_waters_mean":(c+w)/2.,"donor_mean":np.mean(base,axis=0),"donor_median":np.median(base,axis=0),
            "weighted_kinetic":kinetic,"half_weighted_kinetic":.5*kinetic}


def async_methods(amp, model, hours):
    pos=np.asarray(hours)*4
    assert np.all(pos==pos.astype(int))
    ix=pos.astype(int)
    gates={}
    # The third stored convolution is precisely the integrated entry fraction.
    for name in ("entry","native_entry","linear_entry"):
        gates[name+"_RNA"]=np.asarray(model["fits"][name]["basis"])[ix,2]
    # Reconstruct the raw current fraction from the published half-hourly points.
    kim=read_json(Path(__file__).resolve().parents[1]/"results/rb_phase_refeed_validation.json")["observations"]["markers"]
    t,v=zip(*sorted((float(k),float(x)) for k,x in kim.items()))
    vals=np.maximum.accumulate([2.22,*v,84.58])
    gates["recruited"]=np.clip((np.interp(hours,[0,*t,24],vals)-2.22)/(84.58-2.22),0,1)
    z=hours/24.
    gates.update(linear=z,smoothstep=z**3*(10-15*z+6*z*z),asynchronous=(hours>0).astype(float),
                 halfway=.5*(hours>0),baseline=np.zeros(len(hours)))
    return {k:stock_mixture(amp,v) for k,v in gates.items()}


def freeze(raw, weights):
    model=read_json(weights)
    genes,curves=train(raw,model)
    # Gu panels share identical registered times; their values are not opened.
    panels={}
    for stimulus in ("EGF","PDGF","FGF","Serum"):
        t=np.array([.5,1.,2.,4.,8.])
        preds=donor_methods(curves,stimulus)
        panels[stimulus]={"hours":t.tolist(),"methods":{k:interpolate(GRID,v,t).round(5).tolist() for k,v in preds.items()}}
    h,y=receiver(raw,"Giotti",12.)["Giotti"]
    if list(h)!=[-1.,0.,6.,12.]:
        raise ValueError("Unexpected calibration design")
    idx=[i for i,g in enumerate(genes) if g in y and np.isfinite(y[g]).all()]
    enrolled=[genes[i] for i in idx]
    prefixes=np.stack([y[g] for g in enrolled]); prefixes-=prefixes[:,1:2].copy()
    t=np.array([0.,6.,12.,18.,24.])
    preds={k:interpolate(GRID,v[idx],t) for k,v in donor_methods(curves,"Serum").items()}
    preds.update({"async_"+k:v for k,v in async_methods(prefixes[:,0],model,t).items()})
    late={}
    for k,v in preds.items():
        anchors=anchor_projection(t,prefixes[:,1:],v)
        late.update({k+"_"+tag:pred.round(5).tolist() for tag,pred in anchors.items()})
    late["persistence"]=np.repeat(prefixes[:,-1:],2,axis=1).round(5).tolist()
    return {"genes":genes,"gu":panels,"giotti":{"genes":enrolled,"hours":t.tolist(),"tier_one":{k:v.round(5).tolist() for k,v in preds.items()},
               "late":late},"inputs":{p.name:digest(p) for p in [weights,*raw.glob("*GSE*matrix*"),
                 raw/"waters-matrix.gz",raw/"chang-matrix.gz",raw/"GPL3279.annot.gz",raw/"GPL11532.annot.gz"]}}


def score(raw,path,expected):
    if digest(path)!=expected:
        raise ValueError("Forecast seal mismatch")
    lock=read_json(path); report={}
    for filename in ("dermal-GSE104616_series_matrix.txt.gz", "iyer-GSE3901_series_matrix.txt.gz",
                     "GPL11532.annot.gz", "GPL3279.annot.gz"):
        if digest(raw / filename) != lock["inputs"][filename]:
            raise ValueError("Receiving source or identifier mapping changed")
    for study in ("Giotti","Gu"):
        for arm,(t,obs) in receiver(raw,study).items():
            if study=="Giotti":
                fit=lock["giotti"]; source=fit["genes"]
                truth={g:y[1:]-y[1] for g,y in obs.items()}
                t=t[1:]
                fixed=fit["tier_one"]
            else:
                fit=lock["gu"][arm.split("_")[1]]; source=lock["genes"]
                truth=obs;fixed=fit["methods"]
            if list(t)!=fit["hours"]:
                raise ValueError("Frozen and actual times differ")
            ix=[i for i,g in enumerate(source) if g in truth and np.isfinite(truth[g]).all()]
            gs=[source[i] for i in ix]
            y=np.stack([truth[g] for g in gs])
            ps={k:np.array(v)[ix] for k,v in fixed.items()}
            groups={"all":set(gs),"cycle":set(SENTINELS)}
            report[arm]={"full":summarize({k:v[:,t>0] for k,v in ps.items()},y[:,t>0],gs,groups,t[t>0])}
            if study=="Giotti":
                late={k:np.array(v)[ix] for k,v in fit["late"].items()}
                late.update({k:v[:,t>12] for k,v in ps.items()})
                report[arm]["late"]=summarize(late,y[:,t>12],gs,groups,t[t>12])
    return {"forecast_sha256":expected,"results":report}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","score"))
    for k in ("raw","model","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--expected")
    a=p.parse_args()
    out=freeze(a.raw,a.model) if a.mode=="freeze" else score(a.raw,a.model,a.expected)
    write_json(a.output,out)
    print(digest(a.output))
