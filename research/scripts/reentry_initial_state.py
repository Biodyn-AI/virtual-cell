"""Fit recruitment after separating the measured initial S and G2/M cohorts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from reentry_recruitment import stage_samples
from reentry_rpe_transfer import NATIVE_LOCK

INITIAL_LOCK = "e1221aea92f2b9b34c64d2aca8d0a09b89d6638d67cc5d0baa4ad3917b9004dc"

MODES=("stationary","progress_then_G1","progress_daughters")
MODELS=("native_gamma","clock_gamma","clock_logistic","direct_APC_PCHIP","fixed_quintic")


def resident(cycles,hours,mode):
    """Return expected S, G2/M, and all cells per member of each initial cohort."""
    g1,s,g2,m=np.asarray(cycles,dtype=float).T
    g=g2+m
    output={}
    for phase,duration in (("S",s),("G2M",g)):
        weight=np.repeat(duration/duration.sum()/16,16)
        remaining=(duration[:,None]*(np.arange(16)+.5)/16).ravel()
        s_end=remaining if phase=="S" else np.zeros(len(weight))
        divide=remaining + (np.repeat(g,16) if phase=="S" else 0)
        g1n,sn,gn=[np.repeat(a,16) for a in (g1,s,g)]
        whole=g1n+sn+gn
        rows=[]
        for h in hours:
            if mode=="stationary":
                rows.append([float(phase=="S"),float(phase=="G2M"),1.])
                continue
            divided=h>=divide
            counts=np.where(divided,2.,1.)
            in_s=h<s_end
            in_g=(h>=s_end)&~divided
            if mode=="progress_daughters":
                age=np.maximum(0,h-divide)
                rounds=np.floor(age/whole)
                counts[divided]=2**(1+rounds[divided])
                now=np.mod(age,whole)
                in_s |= divided&(now>=g1n)&(now<g1n+sn)
                in_g |= divided&(now>=g1n+sn)
            rows.append([np.dot(counts*weight,in_s),np.dot(counts*weight,in_g),np.dot(counts,weight)])
        output[phase]=np.array(rows)
    return output


def mixture(native,background,initial_s,initial_g2m,eligible):
    if not 0<=initial_s<=1 or not 0<=initial_g2m<=1-initial_s or not 0<=eligible<=1:
        raise ValueError("Invalid measured starting fractions or recruitment probability")
    fraction=1-initial_s-initial_g2m
    counts=(initial_s*np.asarray(background["S"])+initial_g2m*np.asarray(background["G2M"])
            +fraction*eligible*np.asarray(native))
    counts[:,2]+=fraction*(1-eligible)
    return counts[:,:2]/counts[:,2,None]


def fit_q(native,background,cohorts,grid):
    def loss(q):
        errors=[]
        for a in cohorts:
            s,g=np.array(a["S"])/100,np.array(a["G2M"])/100
            pred=mixture(native,background,s[0],g[0],q)
            idx=np.searchsorted(grid,a["hours"][1:])
            errors.append(np.abs(pred[idx]-np.column_stack((s[1:],g[1:]))).mean())
        return np.mean(errors)
    opt=minimize_scalar(loss,method="bounded",bounds=(0,1),options={"xatol":1.e-7})
    return float(min((0.,opt.x,1.), key=loss))


def freeze(folder,raw):
    source=folder/"reentry_recruitment_frozen.json.gz"
    if sha256(source.read_bytes()).hexdigest()!=NATIVE_LOCK:raise ValueError("Original forecast changed")
    locked=json.loads(gzip.decompress(source.read_bytes()))
    report=json.loads(gzip.decompress((folder/"reentry_rpe_fibroblast_transfer.json.gz").read_bytes()))
    assays=report["measurements"]
    grid=np.array(locked["hours"])
    rpe=stage_samples(raw)[0]["RPE1"]
    bg={k:resident(rpe,grid,k) for k in MODES}
    trained={}
    for name in MODELS:
        phase=locked["phase"]["RPE1/"+name]
        pop=np.asarray(phase["population_fold"])
        base=np.column_stack([pop*np.asarray(phase["S"])/100,pop*np.asarray(phase["G2M"])/100,pop])
        q={}
        for mode,b in bg.items():
            q[mode]={}
            for label,group in (("all",("Zhou","Giotti")),("Zhou",("Zhou",)),("Giotti",("Giotti",))):
                q[mode][label]=fit_q(base,b,[assays[k] for k in group],grid)
        trained[name]={"counts":base.tolist(),"q":q}
    return {"hours":grid.tolist(),"initial_cohorts":{mode:{k:v.tolist() for k,v in laws.items()} for mode,laws in bg.items()},
            "models":trained,"phase_forecast_sha256":NATIVE_LOCK,"donor_assays":{k:assays[k] for k in ("Giotti","Zhou","Chen")},
            "fit_target":"mean over studies of post-release mean absolute S and G2/M errors",
            "plan_sha256":sha256((folder.parent/"docs/REENTRY_INITIAL_STATE_PLAN.md").read_bytes()).hexdigest()}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("results","raw","output"):
        cli.add_argument(n,type=Path)
    a=cli.parse_args()
    packed=json.dumps(freeze(a.results,a.raw),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    a.output.write_bytes(gzip.compress(packed,mtime=0))
