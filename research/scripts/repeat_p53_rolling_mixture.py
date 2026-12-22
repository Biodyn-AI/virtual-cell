"""Use earlier realized errors to choose the oscillator contribution in an individual p53 forecast."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_nuclear import score_groups
from repeat_turnover_sparse_source import save_json

WEIGHTS=np.arange(11)/10
BASE="gradient_absolute"
OSC="oscillator_innovation"


def allocate(errors,fields,fraction,penalty):
    pooled=np.empty_like(errors)
    for field in np.unique(fields):
        rows=fields==field;pooled[rows]=errors[rows].mean(axis=0)
    risk=fraction*errors+(1-fraction)*pooled+penalty*WEIGHTS[None,:]
    return WEIGHTS[risk.argmin(axis=1)]


def assess(root):
    estimates={}
    for site in ("harvard","minnesota"):
        with np.load(root/(site+"_early.npz"),allow_pickle=False) as x,np.load(root/(site+"_conventional.npz"),allow_pickle=False) as f,np.load(root/(site+"_outcomes.npz"),allow_pickle=False) as out:
            assert np.array_equal(x["ids"],f["ids"]) and np.array_equal(x["ids"],out["ids"])
            z=x["early"];field=x["field"];cells=x["cell"];names=f["names"].tolist();cols=[names.index(BASE),names.index(OSC)];risk=[]
            for n in (11,13,15,16):
                p=f[f"n{n}"][:,cols];mix=p[:,0,None]+(p[:,1]-p[:,0])[:,None]*WEIGHTS
                risk.append(abs(mix-z[:,n+2,None])/scales(z[:,:n])[:,None])
            risk=np.mean(risk,axis=0);p=f["n19"][:,cols]
            y=out["target"];width=scales(z);weights={"boosting":np.zeros(len(z)),"equal":np.full(len(z),.5),"oscillator":np.ones(len(z))}
            for frac in (0.,.25,.5,1.):
                for penalty in (0.,.01,.03):weights[f"cell{frac}_penalty{penalty}"]=allocate(risk,field,frac,penalty)
        site_values={}
        for name,w in weights.items():
            error=abs(p[:,0]+w*(p[:,1]-p[:,0])-y)/width;obs=np.isfinite(error)
            groups,grouped=score_groups(error[obs,None],field[obs],cells[obs])
            site_values[name]=dict(normalized=float(grouped.mean()),group_errors=grouped[:,0].tolist(),groups=groups.tolist(),
                   mean_weight=float(w.mean()),fraction_using_oscillator=float(np.mean(w>0)))
        estimates[site]=site_values
    ranked=sorted((max(v[name]["normalized"]/v["boosting"]["normalized"] for v in estimates.values()),name)
        for name in weights if name.startswith("cell"))
    accepted=[(s,n) for s,n in ranked if s<1]
    save_json(root/"shape_development/rolling.json",dict(sites=estimates,eligible=accepted,ordered=ranked,
             selection=accepted[0][1] if accepted else None))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);assess(cli.parse_args().root)
