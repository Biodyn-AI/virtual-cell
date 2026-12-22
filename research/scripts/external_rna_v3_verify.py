"""Independent score replay and odd-to-even capture experimental reference."""
import argparse
import json
from pathlib import Path

import numpy as np
from external_rna_v2 import sha


def measures(y, p):
    similarity=[]
    for actual in y:
        valid=np.isfinite(actual)
        actual=actual[valid];c=actual-actual.mean()
        pred=p[:,valid];pred=pred-pred.mean(1,keepdims=True)
        norm=np.linalg.norm(c)*np.linalg.norm(pred,axis=1)
        similarity.append(np.divide(pred@c,norm,where=norm>1e-12,out=np.zeros(len(pred))))
    cor=np.asarray(similarity);diag=np.diag(cor)
    return dict(mae=float(np.nanmean(np.abs(y-p),axis=1).mean()),
                identity=float(np.mean(diag-(cor.sum(1)-diag)/(len(y)-1))))


def verify(folder):
    with np.load(folder/"held.npz") as obs,np.load(folder/"reference.npz") as ref,np.load(folder/"forecasts.npz") as bank:
        ordered=obs["genes"].tolist();axis=[ordered.index(g) for g in bank["genes"]]
        if not np.array_equal(obs["targets"],ref["targets"]) or not np.array_equal(bank["targets"],ref["targets"]):
            raise ValueError("Wrong reference identities")
        if set(obs["groups"])&set(ref["groups"]):raise ValueError("Capture overlap")
        observed=obs["observed"][:,axis];reference=ref["observed"][:,axis]
        if not np.isfinite(reference).all():raise ValueError("Missing feature in experimental reference")
        raw=json.loads((folder/"scores.json").read_text())["metrics"]
        delta=max(abs(v-raw[name][k]) for name in raw for k,v in measures(observed,bank[name]).items())
        if delta>1e-8:raise ValueError("Fresh score replay deviated")
        counts=obs["counts"];rx=ref["counts"]
        checked=dict(max_metric_discrepancy=delta,experimental_reference=measures(observed,reference),
                     odd_reference_sha256=sha(folder/"reference.npz"),
                     held_even_cells=int(counts[:,1:].sum()),held_even_control_cells=int(counts[:,0].sum()),
                     reference_odd_cells=int(rx[:,1:].sum()),reference_odd_control_cells=int(rx[:,0].sum()))
        with np.load(folder/"historical.npz") as hist,np.load(folder/"fit.npz") as fit:
            from external_rna_v3 import options,PRIMARY,INPUTS
            names=hist["targets"].tolist();targets=[names.index(t) for t in bank["targets"]]
            cols=[hist["genes"].tolist().index(g) for g in fit["genes"]]
            q={k:hist[k][targets][:,cols] for k in INPUTS}
            settings=json.loads(str(fit["settings"]))
            pred=next(p for name,cfg,p in options({k:fit[k] for k in INPUTS},fit["y"],q) if name==PRIMARY and cfg==settings)
            checked["portable_replay_max_error"]=float(np.max(abs(pred-bank[PRIMARY])))
            if checked["portable_replay_max_error"]>1e-5:raise ValueError("Portable model replay deviated")
    with np.load(folder/"small_observed.npz") as o,np.load(folder/"small_forecasts.npz") as bank:
        raw=json.loads((folder/"small_scores.json").read_text())["metrics"]
        delta=max(abs(v-raw[name][k]) for name in raw for k,v in measures(o["observed"],bank[name]).items())
        if delta>1e-8:raise ValueError("TF score replay deviated")
        checked["small_max_metric_discrepancy"]=delta
    for path in ("adamson_verified_matrix.gz","GSM2406675_10X001_matrix.mtx.txt.gz"):
        checked[path+"_sha256"]=sha(folder/path)
    (folder/"verification.json").write_text(json.dumps(checked,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("folder",type=Path)
    verify(cli.parse_args().folder)
