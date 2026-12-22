"""Score a previously locked RPE forecast against the following 72 frames."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from kinase_division import auc


def horizon_labels(events, ids):
    if events.ndim != 2 or events.shape[1] <= 576:
        raise ValueError("Expected recorded follow-up through frame 576")
    observed = events[ids, 505:577]
    if not np.isin(observed,(0,1)).all():
        raise ValueError("Incomplete observed division follow-up")
    return (observed == 1).any(axis=1).astype(int)


def score(frozen, expected, folder):
    identity = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if identity != expected:
        raise ValueError("Frozen prediction SHA-256 differs")
    model = json.loads(gzip.decompress(frozen.read_bytes()))
    for name,digest in model["source_sha256"].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed original measurements")
    with (folder/"divisions.csv").open() as handle:
        rows=csv.reader(handle)
        header=next(rows)
        if header[:577] != list(map(str,range(577))):
            raise ValueError("Unexpected frame identity")
        events=np.array(list(rows),dtype=float)
    ids=np.array(model["row_ids"])
    if len(set(ids))!=len(ids) or model["raw_cells"]!=len(events) or model["landmark"]!=504:
        raise ValueError("Frozen population differs")
    y=horizon_labels(events,ids)
    pred={m:np.array(v) for m,v in model["predictions"].items()}
    metrics={m:{"auc":auc(y,p),"brier":float(np.mean((y-p)**2)),"mean_risk":float(np.mean(p))} for m,p in pred.items()}
    rng=np.random.default_rng(7216)
    gain=[]
    for _ in range(2000):
        ix=rng.integers(len(y),size=len(y))
        truth=y[ix]
        if 0<truth.sum()<len(truth):
            a,h=pred["ERK"][ix],pred["history"][ix]
            gain.append([auc(truth,a)-auc(truth,h),np.mean((truth-h)**2-(truth-a)**2)])
    ci=np.quantile(gain,[.025,.975],axis=0)
    return {"frozen_sha256":identity,"metrics":metrics,"n":len(y),"divided":int(y.sum()),"labels":y.tolist(),
            "row_ids":ids.tolist(),"ERK_minus_history_auc_95":ci[:,0].tolist(),
            "history_minus_ERK_brier_95":ci[:,1].tolist(),"eligible_fraction":len(y)/len(events)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen",type=Path)
    p.add_argument("expected")
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    scored=score(args.frozen,args.expected,args.folder)
    args.output.write_bytes(gzip.compress(json.dumps(scored,sort_keys=True,allow_nan=False).encode(),mtime=0))
    print(json.dumps({k:v for k,v in scored.items() if k not in ("labels","row_ids")},indent=2))
