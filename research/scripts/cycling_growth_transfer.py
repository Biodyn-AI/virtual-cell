"""Transfer a measured RB blockade or an empirical growth-rate response to endpoint counts."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from population_arrest_transfer import COLS, DRUGS, bracket, digest, native_bases, records
from phase_clock_transfer import write_json

START = "Mean Total Cell Count Before Treatment"
DOSE = "Small Mol Concentration (uM)"


def effective_growth(control_doublings, amplitude, active_block):
    return -control_doublings * float(np.clip(amplitude * active_block, 0., 1.))


def learn(donors, grid, bases):
    rows = defaultdict(list)
    for donor in donors:
        by_dose = defaultdict(list)
        for r in records(donor,3):
            if r["DrugName"] not in DRUGS:
                continue
            baseline, final, control = (float(r[c]) for c in (START,*COLS))
            if min(baseline,final,control) <= 0:
                continue
            by_dose[r["DrugName"],float(r[DOSE])].append(
                (float(r["Time Point (hr)"]), np.log2(control/baseline), np.log2(final/control)))
        for (drug, dose), obs in by_dose.items():
            t, growth, effect = np.asarray(sorted(obs)).T
            if len(np.unique(t)) != len(t):
                raise ValueError("More than one donor row per clock for a given dose")
            learned = {}
            for hour in (24.,48.,72.):
                g, e = bracket(t,growth,hour), bracket(t,effect,hour)
                if g is not None and g > 0:
                    learned[f"growth_{int(hour)}"] = -e/g
                    learned[f"direct_{int(hour)}"] = e
            for name, basis in {"distributed_entry":bases[drug]["native_delay"],
                                "native_only":bases[drug]["native"],
                                "transit_only":bases[drug]["delay"],"constant":grid}.items():
                keep = (t <= 48.) & (growth>0.)
                x = growth[keep] * np.interp(t[keep],grid,basis) / t[keep]
                amp = -(x @ effect[keep]) / (x @ x)
                block = np.interp(72.,grid,basis)/72.
                learned[name] = -effective_growth(1.,amp,block)
                learned[name+"_unbounded"] = amp * block
            rows[drug,dose].append(learned)
    # Average each physical recording's contribution per dose. The 72-hour
    # direct comparator uses only donors whose acquisition brackets that endpoint.
    return {key:{k:float(np.mean([g[k] for g in values if k in g]))
                 for k in sorted(set().union(*(g.keys() for g in values)))} for key,values in rows.items()}


def fixed_rows(path, outcomes):
    for r in records(path,3):
        drug = r["DrugName"]
        if drug not in DRUGS:
            continue
        growth = float(np.log2(float(r[COLS[1]])/float(r[START])))
        key = (r["Cell"],drug,float(r[DOSE]))
        yield key, growth, float(np.log2(float(r[COLS[0]]) / float(r[COLS[1]]))) if outcomes else None


def freeze(raw, results):
    donors = sorted(raw.glob("Screen2031[234]*"))
    receiving = sorted(raw.glob("Screen2028[123]*"))
    grid, bases = native_bases(results)
    learned = learn(donors, grid, bases)
    outputs = {}
    for path in receiving:
        forecasts = []
        for (cell,drug,dose), growth, _ in fixed_rows(path,False):
            doses = sorted(d for (name,d) in learned if name == drug)
            if not doses[0] <= dose <= doses[-1]:
                continue
            methods = {"no_effect":0.,"complete_arrest":-growth}
            for name in learned[drug,doses[0]]:
                available = [d for d in doses if name in learned[drug,d]]
                if not available[0] <= dose <= available[-1]:
                    raise ValueError("Comparator lacks dose support")
                value = np.interp(np.log(dose),np.log(available),[learned[drug,d][name] for d in available])
                if name.startswith("direct_"):
                    methods[name] = value
                else:
                    methods[name] = -growth*value
                    if name.startswith("growth_"):
                        methods[name+"_bounded"] = effective_growth(growth,value,1.)
            forecasts.append({"key":[cell,drug,dose],"vehicle_doublings":growth,"methods":methods})
        outputs[path.name] = forecasts
    return {"forecasts":outputs, "sources":{p.name:digest(p) for p in donors+receiving}}


def score(raw, frozen, expected):
    if digest(frozen) != expected:
        raise ValueError("Forecast seal differs")
    fits = json.loads(gzip.decompress(frozen.read_bytes()))
    panels = {}
    for name, predictions in fits["forecasts"].items():
        path = raw/name
        if digest(path) != fits["sources"][name]:
            raise ValueError("Fixed-time plate differs")
        originals = list(fixed_rows(path,True))
        obs = {key:y for key,_,y in originals}
        if len(obs) != len(originals):
            raise ValueError("Repeated dose or cell identifier")
        groups = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        actual = []
        for row in predictions:
            cell, drug, dose = row["key"]
            measured = obs[cell,drug,dose]
            actual.append({"key":row["key"],"observed":measured})
            for method, forecast in row["methods"].items():
                groups[method][cell][drug].append(abs(measured - forecast))
        table = {m:{c:{d:float(np.mean(x)) for d,x in drugs.items()} for c,drugs in cells.items()}
                 for m,cells in groups.items()}
        panels[name] = {"observations":actual,"cell_drug_mae":table,
                        "mae":{m:float(np.mean([np.mean(list(ds.values())) for ds in cs.values()])) for m,cs in table.items()}}
    return {"forecast_sha256":expected,"panels":panels}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["freeze","score"])
    for name in ("raw","model_or_freeze","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--expected")
    a=p.parse_args()
    value=freeze(a.raw,a.model_or_freeze) if a.mode=="freeze" else score(a.raw,a.model_or_freeze,a.expected)
    write_json(a.output,value)
    print(digest(a.output))
