"""Challenge the Harvard count model at 72 and an additional held 84 hours."""
import argparse
from pathlib import Path

import numpy as np

from hms48_origin import ROLLING, score_arrays, source, visible_curve
from hms_vehicle_growth_data import digest, physical_rows
from lineage_clock import load, save


def project(count, hours, rate, capacity):
    e=np.exp(rate*hours)
    return float(count*e/(1+(e-1)*count/capacity)) if capacity is not None else float(count*e)


def inferred_capacity(first,second,hours,rate):
    e=np.exp(hours*rate)
    return float((e-1)/(e/second-1/first)) if second < first*e else None


def declining_rate(initial_hour, initial_count, c48, c72):
    # Compare interval-average log rates at their respective midpoints.
    g1=np.log(c48/initial_count)/(48-initial_hour)
    g2=np.log(c72/c48)/24
    dr=(g2-g1)/(60-(48+initial_hour)/2)
    start,end=g2+dr*12,g2+dr*24
    if min(start,end)>=0:
        exponent=.5*(start+end)*12
    elif max(start,end)<=0:
        exponent=0.
    else:
        exponent=.5*max(start,end)**2/abs(dr)
    return float(c72*np.exp(exponent))


def freeze(results):
    f=load(results/"hms48_origin_frozen.json.gz");cal=load(results/"hms48_origin_scores.json.gz")
    prefix=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    first=load(results/"hms_vehicle_growth_observed48.json.gz")["recordings"]
    second=load(results/"hms_vehicle_growth_observed72.json.gz")["recordings"]
    fixed_rate=float(np.mean(list(cal["fixed_hourly_rates"]["51124-1"].values())))
    london=f["hourly_growth_rates"]["London"];early={};late={}
    for n in ROLLING:
        t,c=(np.asarray(prefix[n][k]) for k in ("hours","counts"))
        d=np.array([72.,84.])-t[-1]
        base={"first_day_linear":(c[-1]+d*(c[-1]-c[0])/(t[-1]-t[0])).tolist(),
              "first_day_exp":(c[-1]*np.exp(d*np.log(c[-1]/c[0])/(t[-1]-t[0]))).tolist()}
        for label,rate in (("London",london),("fixed_tagged",fixed_rate)):
            curve,_=visible_curve(t,c,[72.,84.],rate)
            base[label+"_recovery"]=curve.tolist()
            base[label]=(c[-1]*np.exp(d*rate)).tolist()
        early[n]=base
        c48,c72=first[n]["observed"][-1],second[n]["observed"][-1]
        projected=declining_rate(t[-1],c[-1],c48,c72)
        cap=inferred_capacity(c48,c72,24,fixed_rate)
        late[n]={"inferred_capacity":cap,"predictions":{"persistence":c72,
                 "recent_linear":c72+.5*(c72-c48),"recent_exp":c72*np.sqrt(c72/c48),
                 "London":project(c72,12,london,None),"fixed_tagged":project(c72,12,fixed_rate,None),
                 "inferred_capacity":project(c72,12,fixed_rate,cap),"reference_capacity":project(c72,12,fixed_rate,28500),
                 "recent_rate_decline":projected}}
    return {"early":early,"late":late,"calibration_sha256":digest(results/"hms48_origin_scores.json.gz"),
            "registered_plan_sha256":digest(Path(__file__).resolve().parents[1]/"docs/HMS48_ORIGIN_LATE_PLAN.md")}


def score(raw,results,locked,expected):
    if digest(locked)!=expected:raise ValueError("Inconsistent late forecast")
    reg=load(locked)
    initial=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    y72=load(results/"hms_vehicle_growth_observed72.json.gz")["recordings"]
    y48=load(results/"hms_vehicle_growth_observed48.json.gz")["recordings"]
    y84={};detail={}
    for n in ROLLING:
        path=source(raw,n)
        if digest(path)!=initial[n]["source_sha256"]:raise ValueError("Changed technical workbook")
        t={}
        for p,h,rec in physical_rows(path,0):t.setdefault(p,set()).add(h)
        brackets={p:[max(x for x in ts if x<=84),min(x for x in ts if x>=84)] for p,ts in t.items()}
        rows={p:{} for p in t}
        for p,h,rec in physical_rows(path,0,brackets):
            if rec is not None:
                if h in rows[p] and rows[p][h]!=rec[1]: raise ValueError("Multiple control values")
                rows[p][h]=rec[1]
        estimates={p:float(np.interp(84,b,[rows[p][h] for h in b])) for p,b in brackets.items()}
        detail[n]={"brackets":brackets,"plate_estimates":estimates}
        y84[n]=float(np.mean(list(estimates.values())))
    truths=np.array([[y72[k]["observed"][-1],y84[k]] for k in ROLLING])
    early={k:[reg["early"][n][k] for n in ROLLING] for k in reg["early"][ROLLING[0]]}
    late={k:[reg["late"][n]["predictions"][k] for n in ROLLING] for k in reg["late"][ROLLING[0]]["predictions"]}
    early["held_peer_aligned"]=[];late["held_peer_aligned"]=[]
    for n in ROLLING:
        others=[i for i in ROLLING if i!=n]
        anchor=initial[n]["counts"][-1]
        donor=np.array([[y72[j]["observed"][-1],y84[j]] for j in others])
        origin=np.array([y48[j]["log_interpolated_counts_at_anchor"][n] for j in others])
        early["held_peer_aligned"].append((anchor*np.exp(np.mean(np.log(donor/origin[:,None]),axis=0))).tolist())
        late["held_peer_aligned"].append(float(y72[n]["observed"][-1]*np.exp(np.mean(np.log(donor[:,1]/donor[:,0])))))
    return {"frozen_sha256":expected,"brackets84":detail,"observed_72_84":truths.tolist(),
            "early_scores":{k:score_arrays(truths,v) for k,v in early.items()},
            "late_scores":{k:score_arrays(truths[:,-1],v) for k,v in late.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("mode",choices=("freeze","score"))
    for n in ("raw","results","output"):p.add_argument(n,type=Path)
    p.add_argument("--locked",type=Path);p.add_argument("--sha256");a=p.parse_args()
    v=freeze(a.results) if a.mode=="freeze" else score(a.raw,a.results,a.locked,a.sha256)
    save(a.output,v);print(digest(a.output))
