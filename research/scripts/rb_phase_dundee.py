"""Freeze Dundee MCF10A count predictions from HMS dose-matched recordings."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from cycling_growth_transfer import START, DOSE
from population_arrest_transfer import COLS, bracket, records, native_bases


def donor_grid(path):
    doses = {}
    for row in records(path,3):
        if row["DrugName"] != "Palbociclib":
            continue
        dose = float(row[DOSE])
        if dose <= 0:
            continue
        base, treated, control = [float(row[k]) for k in (START,*COLS)]
        if min(base,treated,control) <= 0:
            continue
        doses.setdefault(dose,[]).append((float(row["Time Point (hr)"]),np.log2(treated/control),np.log2(control/base)))
    if 1 in doses:
        return np.asarray(sorted(doses[1])).T,[1.]
    low = max(d for d in doses if d<1)
    high = min(d for d in doses if d>1)
    a,b = [np.asarray(sorted(doses[d])).T for d in (low,high)]
    if not np.array_equal(a[0],b[0]):
        raise ValueError("Different clock grids across adjacent donor doses")
    weight = -np.log(low)/(np.log(high)-np.log(low))
    return a+(b-a)*weight,[low,high]


def forecast(raw, results):
    files = sorted(raw.glob("Screen2031[234]*"))
    if len(files) != 3:
        raise ValueError("Expected three HMS physical recordings")
    grid,basis = native_bases(results)
    bases = {**basis["Palbociclib"], "equal_rate":grid}
    rows = {}
    for path in files:
        (t,y,g),doses = donor_grid(path)
        donor = {"doses_uM":doses,"last_hour":float(t[-1]),"methods":{}}
        measured24, growth24 = (bracket(t,v,24.) for v in (y,g))
        for hour in [48.,72.]:
            target = bracket(t,y,hour)
            growth = bracket(t,g,hour)
            methods = {"no_effect":[0.,0.,0.],"24h/persistence":[0.,1.,0.],
                       "24h/continue_ratio_rate":[0.,hour/24,0.],"24h_control/complete_arrest":[0.,1.,-1.]}
            if target is not None:
                methods["HMS_measured_direct"] = [target,0.,0.]
                methods["24h/HMS_change"] = [target-measured24,1.,0.]
                if growth > growth24:
                    inc_block = np.clip(-(target-measured24)/(growth-growth24),0,1)
                    methods["24h_control/HMS_incremental_fraction"] = [0.,1.,-inc_block]
            for name,shape in bases.items():
                xh,x24 = np.interp([hour,24.],grid,shape)
                methods["24h/"+name] = [0.,xh/x24,0.]
                for prefix in (24,48):
                    keep = t <= prefix
                    donor_shape = np.interp(t[keep],grid,shape)
                    scale = np.dot(y[keep],donor_shape)/np.dot(donor_shape,donor_shape)
                    methods[f"HMS_{prefix}h/{name}"] = [scale*xh,0.,0.]
                    methods[f"24h/HMS_{prefix}h_{name}_change"] = [scale*(xh-x24),1.,0.]
                    positive = keep & (g>0) & (t>0)
                    x = g[positive]*np.interp(t[positive],grid,shape)/t[positive]
                    amp = -np.dot(x,y[positive])/np.dot(x,x)
                    block = np.clip(amp*(xh-x24)/(hour-24),0,1)
                    methods[f"24h_control/HMS_{prefix}h_{name}"] = [0.,1.,-block]
            donor["methods"][int(hour)] = methods
        rows[path.name] = donor
    summary = {}
    for hour in (48,72):
        groups = [r["methods"][hour] for r in rows.values()]
        summary[hour] = {name:np.mean([g[name] for g in groups if name in g],axis=0).tolist()
                         for name in sorted(set().union(*(g.keys() for g in groups)))}
    return {"conditional_form":"constant + beta * Dundee_24h_log2_drug_control + gamma * log2(control_t/control_24)",
            "primary_by_tier":["HMS_48h/native_delay","24h/native_delay","24h_control/HMS_48h_native_delay"],
            "coefficients":summary,"donors":rows,"source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in [*files,Path(__file__)]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","results","output"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(forecast(a.raw,a.results),allow_nan=False,sort_keys=True).encode(),mtime=0))
