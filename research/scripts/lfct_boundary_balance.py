"""Assess growing-field traffic at balanced flux without deleting track turnover."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from lfct_growth_model import history, step_table
from lineage_clock import load, save


def advance(live, dividing, loss, entry_per_cell, current_count, balanced):
    remaining = live-dividing
    leaving = loss*remaining
    surviving = remaining-leaving
    after = np.zeros_like(live)
    after[:,1:] = surviving[:,:-1]
    after[:,-1] += surviving[:,-1]
    after[1,0] = 2*dividing.sum()
    after[0,0] = leaving.sum() if balanced else entry_per_cell*current_count
    return after


def run(prefix, original):
    source, phase = load(prefix),load(original)
    source_hash = sha256(prefix.read_bytes()).hexdigest()
    if source_hash!=phase["source_sha256"] or phase["model_sha256"]!=sha256(Path(__file__).with_name("lfct_growth_model.py").read_bytes()).hexdigest():
        raise ValueError("Original phase model and prefix do not match")
    hours = np.array(phase["target_hours"])
    step = .25
    bins = int(max(hours)/step)+4
    risk = step_table(step,bins)
    output = {}
    for name, field in source["fields"].items():
        if field["hours"][-1]!=24:
            raise ValueError("Expected a 24 h prefix")
        h=history(field)
        n=h["counts"]; dt=np.diff(h["hours"])
        d=phase["fields"][name]["diagnostics"]
        exit_c= -np.expm1(-step*h["exits"].sum()/np.dot(n[:-1]-h["division"], dt))
        ingress=step*h["entries"].sum()/np.dot(n[:-1],dt)
        initial=np.zeros((2,bins))
        for known, age in h["present"]:
            initial[int(known),round(age/step)]+=1
        result={}
        for mode in ("balanced","proportional"):
            live=initial.copy()
            values=[n[-1]]
            for _ in range(round((max(hours)-24)/step)):
                count=live.sum()
                scale=d["rate_multiplier"]*np.exp(np.clip(-d["density_slope"]*(count/n[-1]-1),-8,8))
                dividing=live*np.minimum(1.,scale*risk)
                live=advance(live,dividing,exit_c,ingress,count,mode=="balanced")
                values.append(live.sum())
            result[mode]=np.interp(hours-24,np.arange(len(values))*step,values).tolist()
        output[name]=result
    return {"fields":output,"target_hours":hours.tolist(),"prefix_sha256":source_hash,
            "original_sha256":sha256(original.read_bytes()).hexdigest(),"model_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prefix","original","output"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    save(args.output,run(args.prefix,args.original))
    print(sha256(args.output.read_bytes()).hexdigest())
