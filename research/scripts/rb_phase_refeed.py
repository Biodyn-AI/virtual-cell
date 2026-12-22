"""Forecast the time course of MCF10A pRB re-entry after 48 h mitogen withdrawal."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rb_phase import RB, exchange, pools, percent
from rb_phase_min_drug import read_gz


def literal_simulation(hours):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus

    cell, _, _, fingerprint = preparation(1.e-9, 1)
    def feed(state):
        s = add_ligand_bolus(cell.species,exchange(cell,state),"E",3120.)
        return add_ligand_bolus(cell.species,s,"INS",10000/5.808)
    fed = solve(cell,feed(cell.initial_state),[0.,2880.],1.e-9).y[:,-1]
    withdrawn = solve(cell,exchange(cell,fed),[0.,2880.],1.e-9).y[:,-1]
    series = solve(cell,feed(withdrawn),hours*60,1.e-9).y
    idx = [cell.species.index(k) for k in RB]
    return dict(zip(RB,series[idx].tolist())), fingerprint


def run(folder):
    hours = np.arange(0.,24.5,.5)
    f = folder/"rb_phase_min_frozen.json.gz"
    parent = read_gz(f)
    at48 = parent["hours"].index(48)
    native = {k:v[at48:] for k,v in parent["curves"]["release"].items()}
    literal,fingerprint = literal_simulation(hours)
    assert fingerprint == parent["model_sha256"]
    min_end = [2.18,84.56]
    min_protein = pools(native)["S807_811"][[0,-1]]
    donor = parent["calibration"]["none_S807_811"]
    pred = {}
    for arm,curves in [("literal_20ug",literal),("conventional_20ng",native)]:
        raw = pools(curves)["S807_811"]
        pred[arm+"/Worster"] = percent(raw,donor["model"],donor["observed"],"lognormal")
        pred[arm+"/Min"] = percent(raw,min_protein,min_end,"lognormal")
        pred[arm+"/Min_endpoints"] = percent(raw,raw[[0,-1]],min_end,"lognormal")
    phi = hours/24
    sigmoid = 1/(1+np.exp(-np.log(19)*(2*phi-1)))
    for key,fraction in {"arrest":np.zeros_like(phi),"immediate":np.where(phi>0,1,0),
                         "halfway":np.full_like(phi,.5),"linear":phi,
                         "smoothstep":phi**2*(3-2*phi),"smootherstep":phi**3*(10-15*phi+6*phi**2),
                         "linear_4h_lag":np.maximum(0,hours-4)/20,
                         "logistic":(sigmoid-sigmoid[0])/(sigmoid[-1]-sigmoid[0])}.items():
        pred[key] = min_end[0]+fraction*(min_end[1]-min_end[0])
    return {"hours":hours.tolist(),"primary":"literal_20ug/Min","model_sha256":fingerprint,
            "source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),f)},
            "predicted":{k:v.tolist() for k,v in pred.items()},"native_literal":literal,
            "conventional_ng_ml":20,"literal_ng_ml":20000}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(run(args.folder),sort_keys=True,allow_nan=False).encode(),mtime=0))
