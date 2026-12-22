"""Transit the frozen S-entry forecasts through independent PCNA-based phase durations."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rb_phase_min_drug import read_gz
from reentry_recruitment import phase_percentages


def freeze(parent,waters):
    full=read_gz(parent)
    matched=read_gz(waters)
    t=np.arange(0.,72.25,.25)
    average=np.array([4.04,8.97,6.52,48/60])
    sd=np.array([1.78,1.63,1.99,6.4/60])
    rng=np.random.default_rng(747)
    durations=rng.gamma((average/sd)**2,sd**2/average,size=(8192,4))
    entries={name.split("/")[1]:np.interp(t,full["hours"],cdf)/100 for name,cdf in full["apc_entry"].items()
             if name.startswith("conventional/")}
    entries.update({"waters/"+k:np.interp(t,matched["hours"],v["first_S_entry"])/100 for k,v in matched["projection"].items()})
    curves={}
    for name,cdf in entries.items():
        pct=phase_percentages(t,cdf,durations)
        curves[name]={k:v[::2].tolist() for k,v in pct.items()}
    return {"hours":t[::2].tolist(),"phase":curves,"mean_h":average.tolist(),"sd_h":sd.tolist(),
            "sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in (parent,waters,Path(__file__))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("recruitment","waters","output"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(freeze(a.recruitment,a.waters),sort_keys=True,allow_nan=False).encode(),mtime=0))
