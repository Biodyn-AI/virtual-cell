"""Compare the later local-validation rule on both previously scored condition-mean panels."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from exchange_adaptive_reference import adaptive
from score_exchange_reference_transfer import HEK_FILE, HEK_TIMES, HU_FILE, HU_TIMES, hek, huijer, save


def compare(curves, control, clocks, analytes):
    ref = curves[control].mean(axis=1)
    arms={}
    for c,y in curves.items():
        if c==control:
            continue
        levels = y.mean(axis=1)
        scored=[]
        for m,early in enumerate(levels):
            for i in (3,4):
                forecasts,_=adaptive(early[:3].tolist(),ref[m,:3].tolist(),clocks[:3],clocks[i],ref[m,i])
                scored.append({method:abs(float(v)-float(early[i])) for method,v in forecasts.items()})
        arms[c]={method:mean(r[method] for r in scored) for method in scored[0]}
    return {"analytes":analytes,"conditions":arms,"mean_condition_mM":{m:mean(v[m] for v in arms.values()) for m in next(iter(arms.values()))}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=cli.parse_args()
    h,n=huijer(args.source/HU_FILE)
    k,kn=hek(args.source/HEK_FILE,False)
    observed,_=hek(args.source/HEK_FILE,True)
    for c,y in observed.items():
        k[c]=np.concatenate([k[c],y],axis=2)
    save(args.results/"exchange_reference_retrospective.json.gz",
         {"Huijer":compare(h,"E_0",HU_TIMES,n),"Perez":compare(k,"Control",HEK_TIMES,kn)})
