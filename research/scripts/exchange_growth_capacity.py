"""Predict finite substrate depletion and lactate production from recipient growth and early medium data."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import wrightomega

from exchange_adaptive_reference import WINDOWS, adaptive, mM, nearest, tables
from score_exchange_reference_transfer import save

GROWTH_SHA = {"hepg2":"01cd520de09c444c2d3fe18407bc3838bf81c0a56e2362dce70f597aa5ed4f57",
              "huh7":"9aaa08ec10d38dfbf33f46af7ab2b62dd7a0c7c04c184a6ae83fe15b851a27ec"}


def line(x, y, future):
    x, y = np.array(x,dtype=float), np.array(y,dtype=float)
    slope = sum((x-x.mean())*(y-y.mean())) / sum((x-x.mean())**2)
    return y.mean() + slope*(future-x.mean())


def substrate(times, levels, future, growth, km):
    """Solve integrated Michaelis–Menten depletion under constant exponential cell growth."""
    age = np.array([*times,future],dtype=float) - times[0]
    values = np.array(levels,dtype=float)
    if (len(times) < 2 or len(times)!=len(values) or not np.all(np.diff(age)>0)
            or not np.isfinite(values).all() or not np.isfinite(growth) or not km>=0):
        raise ValueError("Expected a finite observed curve and a later forecast clock")
    biomass = np.expm1(age*growth)/growth if growth else age
    constant_rate = max(0.,line(biomass[:-1],values,biomass[-1]))
    if km==0 or values[-1]>=values[0] or min(values)<=0:
        return constant_rate
    if math.isinf(km):
        return math.exp(line(biomass[:-1],np.log(values),biomass[-1]))
    integrated = line(biomass[:-1],values + km*np.log(values),biomass[-1])
    return float(km * wrightomega(integrated/km - math.log(km)))


def lactate_yield(glucose,lactate):
    if glucose[0]-glucose[-1] <= .1 or lactate[-1]<=lactate[0]:
        return None
    g,l = np.asarray(glucose),np.asarray(lactate)
    rate = -sum((g-g.mean())*(l-l.mean())) / sum((g-g.mean())**2)
    return max(0.,min(2.,rate))


def growth_rates(directory):
    rates = {}
    for cell, expected in GROWTH_SHA.items():
        path = directory/(cell+"-growthData.txt")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("Changed cell count data")
        groups = {}
        with path.open() as f:
            for r in csv.DictReader(f,delimiter="\t"):
                t = float(r["time"])
                if t <= 48 and r["value"].lower() != "nan":
                    groups.setdefault(r["condition"],{}).setdefault(t,[]).append(float(r["value"]))
        for c,by_time in groups.items():
            times = sorted(by_time)
            y = [math.log(mean(by_time[t])) for t in times]
            rates[cell,c] = float(line(times,y,1) - line(times,y,0))
    return rates


def freeze(directory,prior):
    cells = tables(directory)
    growth = growth_rates(directory)
    rows = []
    for old in prior["rows"]:
        cell,condition,m = old["cell"],old["glucose"],old["nutrient"]
        table=cells[cell]
        y,ref = table[condition,m],table["6",m]
        pairs = old["early_pairs"]
        t = [a for a,b in pairs]
        levels = [mM(y[a]) for a in t]
        controls = [mM(ref[b]) for a,b in pairs]
        horizons = [(old["horizon"],old["recipient_time"],old["control_time"])]
        if old["horizon"]=="day3" and m in ("Glucose","Lactate","Pyruvate"):
            horizons += [("extra",v,v) for v in sorted(y) if 50<v<=88 and v in ref and v!=old["recipient_time"]]
        for name,future,ref_time in horizons:
            rate = growth[cell,condition]
            base,_ = adaptive(levels,controls,t,future,mM(ref[ref_time]))
            biom = substrate(t,levels,future,rate,0.)
            finite = substrate(t,levels,future,rate,1. if m=="Glucose" else float("inf"))
            pred = {**base,"biomass":biom,"finite_substrate":finite,"coupled_zero_K":biom,"coupled_finite":finite}
            if m=="Lactate":
                glc = table[condition,"Glucose"]
                if all(tm in glc for tm in t):
                    early_glc = [mM(glc[tm]) for tm in t]
                    yield_ratio = lactate_yield(early_glc,levels)
                    if yield_ratio is not None:
                        for key,k in (("coupled_zero_K",0.),("coupled_finite",1.)):
                            g = substrate(t,early_glc,future,rate,k)
                            pred[key] = max(0.,levels[-1] + yield_ratio*(early_glc[-1]-g))
            rows.append(dict(cell=cell,glucose=condition,nutrient=m,horizon=name,recipient_time=future,
                             early_times=t,growth_per_h=rate,predictions=pred))
    return {"rows":rows,"growth_sha256":GROWTH_SHA}


def score(frozen,directory):
    cells=tables(directory)
    rows=frozen["rows"]
    for r in rows:
        r["observed_mM"]=mM(cells[r["cell"]][r["glucose"],r["nutrient"]][r["recipient_time"]])
    summary={}
    for horizon in ("day3","day6","extra"):
        summary[horizon]={}
        for panel in ("all","glucose_lactate","other"):
            selected = [r for r in rows if r["horizon"]==horizon and (panel=="all" or
                        (r["nutrient"] in {"Glucose","Lactate"})==(panel=="glucose_lactate"))]
            methods=selected[0]["predictions"]
            arms=sorted({(r["cell"],r["glucose"]) for r in selected})
            grouped={}
            for arm in arms:
                arm_rows=[r for r in selected if (r["cell"],r["glucose"])==arm]
                analytes=sorted({r["nutrient"] for r in arm_rows})
                grouped["_".join(arm)]={m:mean(mean(abs(r["observed_mM"]-r["predictions"][m]) for r in arm_rows if r["nutrient"]==a)
                                                  for a in analytes) for m in methods}
            summary[horizon][panel]={"n":len(selected),"by_medium":grouped,"equal_arm_mae_mM":{
                m:mean(v[m] for v in grouped.values()) for m in methods}}
    return {"summary":summary,"rows":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score"))
    cli.add_argument("directory",type=Path)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=cli.parse_args()
    path=args.results/"exchange_growth_frozen.json.gz"
    if args.mode=="freeze":
        prior=json.loads(gzip.decompress((args.results/"exchange_liver_frozen.json.gz").read_bytes()))
        save(path,freeze(args.directory,prior))
    else:
        report=score(json.loads(gzip.decompress(path.read_bytes())),args.directory)
        report["frozen_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(args.results/"exchange_growth_scores.json.gz",report)
