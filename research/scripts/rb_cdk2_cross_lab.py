"""Transfer independently measured CDK2 activity to the Cornwell division experiment."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit,logit

from lineage_clock import load, save
from rb_cdk2_state import matrices
from rb_independent_division import ARMS, CLOCKS, SHEETS, SOURCE_SHA, digest, resolve
from rb_inheritance_transfer import equal_weights,metrics
from rb_lineage_division import AGES,coefficients


def freeze(folder):
    paths=sorted(folder.glob("cellinfo_*.json.gz"))
    if len(paths)!=8:
        raise ValueError("Expected eight independent-donor source sites")
    rows=[r for p in paths for r in load(p)["rows"] if r["cdk2"] is not None]
    age=np.array([r["age"] for r in rows])
    flags=np.array([r["mother_hours"] is not None for r in rows])
    cdk=np.array([r["cdk2"] for r in rows])
    design=matrices(age,flags,cdk,np.zeros(len(rows)))
    y=np.array([r["split"] for r in rows],float)
    weights=equal_weights(rows)
    return {"coefficients":{k:coefficients(design[k],y,weights,False) for k in ("age","age_known","age_state","age_interaction")},
            "source_hashes":{p.name:digest(p) for p in paths},"landmarks":len(rows)}


def measurement(signal,index):
    recent=np.asarray(signal[max(0,index-4):index+1],float)
    valid=recent[np.isfinite(recent)&(recent>0)]
    return float(np.median(valid)) if len(valid)>=3 else None


def interpolate(age,level,coefs):
    grid=np.array(AGES)
    if np.any((age<grid[0])|(age>grid[-1])):
        raise ValueError("Age outside external donor support")
    hi=np.clip(np.searchsorted(grid,age),1,len(grid)-1)
    fraction=(age-grid[hi-1])/(grid[hi]-grid[hi-1])
    blank=np.zeros(len(age))
    lower=matrices(grid[hi-1],blank,level,blank)
    upper=matrices(grid[hi],blank,level,blank)
    return {k:(1-fraction)*expit(lower[k]@b)+fraction*expit(upper[k]@b) for k,b in coefs.items()}


def receiver_signals(book,arm,sheet,rows):
    from collections import defaultdict
    by_id=defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    lookup={}
    source=iter(book[f"ED Fig. 3a CDK2 ({sheet})"].values)
    header=next(r for r in source if r[0]=="Time relative to treatment (hrs)")
    times=header[1:208]
    ix={h:times.index(h) for h in CLOCKS}
    for line in source:
        ident=line[0]
        if ident not in by_id:continue
        for row in by_id[ident]:
            key=(ident,row["hour"])
            reading=measurement(line[1:208],ix[row["hour"]])
            if key in lookup and lookup[key]!=reading:
                raise ValueError(f"Conflicting reporter identity in {arm}")
            lookup[key]=reading
    if len(lookup)!=len(rows):
        raise ValueError("Unmatched receiving observation")
    return [lookup[r["id"],r["hour"]] for r in rows]


def score(workbook,fit,results):
    from openpyxl import load_workbook
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Source workbook checksum mismatch")
    events=load(results/"rb_independent_observed.json.gz")
    baselines=[load(results/(name+".json.gz"))["probabilities"] for name in
               ("rb_independent_native_held_frozen","rb_independent_race.1_frozen")]
    if events["source_sha256"]!=SOURCE_SHA:
        raise ValueError("Mismatched event ledger")
    summary={}
    book=load_workbook(workbook,read_only=True,data_only=True)
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            original=events["observations"][arm]
            observed=receiver_signals(book,arm,sheet,original)
            rows=[r for r,s in zip(original,observed) if s is not None]
            cdk=np.array([s for s in observed if s is not None])
            y=np.array([r["event"] for r in rows],bool)
            hours=np.array([r["hour"] for r in rows])
            pred=interpolate(np.array([r["age"] for r in rows]),cdk,fit["coefficients"])
            evidence=logit(pred["age_interaction"])-logit(pred["age_known"])
            for baseline in baselines:
                for label,grid in baseline[arm].items():
                    q=resolve(grid,rows)
                    pred[label]=q
                    # A fixed unit-slope update transfers within-age reporter
                    # evidence while preserving the target's prior probability.
                    pred[label+"_CDK2"]=expit(logit(np.clip(q,1.e-8,1-1.e-8))+evidence)
            groups={}
            for name,mask in (("all",np.ones(len(rows),bool)),("resolved",[r["resolved"] for r in rows])):
                by_time={}
                for h in CLOCKS:
                    picked=mask&(hours==h)
                    by_time[str(h)]={k:metrics(y[picked],v[picked]) for k,v in pred.items()}
                groups[name]={"by_hour":by_time,"mean":{k:{m:float(np.mean([t[k][m] for t in by_time.values()
                                     if t[k][m] is not None])) for m in ("auc","brier")} for k in pred}}
            summary[arm]={"eligible":len(original),"included":len(rows),"positive":int(sum(y)),
                          "cells":len({r["id"] for r in rows}),"groups":groups}
    finally:
        book.close()
    return {"arms":summary,"source_sha256":SOURCE_SHA}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    run=p.add_subparsers(dest="stage",required=True)
    f=run.add_parser("freeze");f.add_argument("source",type=Path);f.add_argument("output",type=Path)
    s=run.add_parser("score")
    for k in ("workbook","fit","results","output"):
        s.add_argument(k,type=Path)
    s.add_argument("--sha256",required=True)
    a=p.parse_args()
    if a.stage=="freeze":
        answer=freeze(a.source)
    else:
        if digest(a.fit)!=a.sha256:
            p.error("Frozen donor coefficients differ from the expected file")
        answer=score(a.workbook,load(a.fit),a.results)
        answer["fit_sha256"]=a.sha256
    save(a.output,answer)
