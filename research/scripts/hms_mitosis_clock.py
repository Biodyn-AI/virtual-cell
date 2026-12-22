"""Transport measured mammary-cell division intervals to Harvard counts and Clemson daughters."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from hms_vehicle_growth import euler_lotka
from lfct_growth_model import araujo_cycles, stage_hazard
from lineage_clock import load, save
from rb_lineage_division import assess


def lifetime_law(times, events, competing):
    """Product-limit survival or cumulative incidence with loss as a competing endpoint."""
    times, events = np.asarray(times,float), np.asarray(events)
    unique, group = np.unique(times,return_inverse=True)
    total = np.bincount(group)
    at_risk = np.cumsum(total[::-1])[::-1]
    deaths = np.bincount(group,weights=(events=="division"),minlength=len(total))
    losses = np.bincount(group,weights=(events=="loss"),minlength=len(total)) if competing else np.zeros(len(total))
    remaining = np.cumprod(1-(deaths+losses)/at_risk)
    before = np.r_[1.,remaining[:-1]]
    mass = before*deaths/at_risk
    active = deaths>0
    return {"times":unique[active].tolist(),"event_mass":mass[active].tolist(),"tail":float(1-mass.sum()),
            "all_times":unique.tolist(),"survival":remaining.tolist()}


def cycle_distribution(cycles,window,method):
    cycles=np.asarray(cycles,dtype=float)
    if not len(cycles) or min(cycles)<=0 or (method!="complete" and np.any(cycles>=window)):
        raise ValueError("Unidentifiable complete-cycle observation weights")
    hours,counts=np.unique(cycles,return_counts=True)
    def weights(rate):
        weights=counts.astype(float)
        if method=="uniform_births":
            weights/=(window-hours)
        elif method=="growing_births":
            weights/=np.expm1(rate*(window-hours))
        elif method!="complete":
            raise ValueError("Unknown observation model")
        return weights/weights.sum()
    rate=brentq(lambda r:2*np.dot(weights(r),np.exp(-r*hours))-1,1e-9,2.)
    mass=weights(rate)
    return {"times":hours.tolist(),"event_mass":mass.tolist(),"tail":0.,"rate":float(rate),
            "all_times":hours.tolist(),"survival":np.clip(1-np.cumsum(mass),0,1).tolist()}


def laplace_clock(law):
    times,mass=np.array(law["times"]),np.array(law["event_mass"])
    if mass.sum()<=.5:
        return None
    return float(brentq(lambda r:2*np.dot(mass,np.exp(-r*times))-1,1.e-12,3.))


def future_risk(law,age):
    times,mass=np.array(law["times"]),np.array(law["event_mass"])
    i=np.searchsorted(law["all_times"],age,side="right")
    alive=1. if i==0 else law["survival"][i-1]
    # No survival information at this age: expose that unsupported case.
    return None if alive<1e-10 else float(np.clip(mass[(times>age)&(times<=age+6)].sum()/alive,0,1))


def supported_forecasts(law,rows):
    by_age={a:future_risk(law,a) for a in sorted({r["age"] for r in rows})}
    missing=[a for a,p in by_age.items() if p is None]
    # A Jeffreys half event and half nonevent give 1/2 at an empty risk set.
    # Score again on common support so that this arbitrary fallback is visible.
    return np.array([.5 if by_age[r["age"]] is None else by_age[r["age"]] for r in rows]),missing


def freeze(folder):
    sources={p.stem.split(".")[0]:load(p) for p in sorted(folder.glob("*.json.gz"))
             if p.name.startswith(("IMT_", "cellinfo_"))}
    movie={k:v for k,v in sources.items() if k.startswith("cellinfo_")}
    manuals={k:v for k,v in sources.items() if k.startswith("IMT_")}
    expected={f"cellinfo_{well}_12_{site}" for well in range(1,5) for site in (1,2)}
    if set(movie)!=expected or set(manuals)!={"IMT_WT","IMT_2C","IMT_2C_fluo"}:
        raise ValueError("Missing original tree groups")
    summary,laws={},{}
    for k,g in movie.items():
        durations=np.array(g["hours_at_end"])
        events=np.array(g["event_at_end"])
        summary[k]={"n":len(events),"division":int(sum(events=="division")),"loss":int(sum(events=="loss")),
                    "censored":int(sum(events=="censored")),"frames":g["frames"],
                    "completed_median":float(np.median(durations[events=="division"])),
                    "under_6h_fraction_of_completed":float(np.mean(durations[events=="division"]<6))}
    for k,g in manuals.items():
        cycles=g["completed_hours"]
        summary[k]={"families":g["families"],"completed":len(cycles),"median_hours":float(np.median(cycles))}
        # 48h is the reported observation length in Fig 1. Show the manual
        # samples without correction as well as under finite-window assumptions.
        for method in ("complete","uniform_births","growing_births"):
            laws[k+"_"+method]=cycle_distribution(cycles,48.,method)
    checked={name:g["checked_complete_hours"] for name,g in movie.items()}
    # Film duration is the interval between the first and last source frames.
    windows={(g["frames"]-1)/5 for g in movie.values()}
    if len(windows)!=1 or not all(checked.values()):
        raise ValueError("Incomplete manually verified fields or discordant movie windows")
    for method in ("complete","uniform_births","growing_births"):
        laws["fig1_checked_"+method]=cycle_distribution([t for v in checked.values() for t in v],min(windows),method)
    for name,cycles in checked.items():
        summary[name].update(checked_ids=movie[name]["checked_ids"],checked_cycles=len(cycles),
                             checked_median=float(np.median(cycles)))
    omit_well={str(well):cycle_distribution([t for k,v in checked.items() if k.split("_")[1]!=str(well) for t in v],
                                             min(windows),"complete")["rate"] for well in range(1,5)}
    pooled_time=[x for g in movie.values() for x in g["hours_at_end"]]
    pooled_event=[x for g in movie.values() for x in g["event_at_end"]]
    for name,compete in (("all_tracks_loss_censored",False),("all_tracks_loss_competing",True)):
        law=lifetime_law(pooled_time,pooled_event,compete)
        law["rate"]=laplace_clock(law)
        laws[name]=law
    complete=[t for t,e in zip(pooled_time,pooled_event) if e=="division" and t>0]
    laws["all_tracks_completed_only"]=cycle_distribution(complete,100.,"complete")
    return {"input_mat_sha256":{k:v["mat_sha256"] for k,v in sources.items()},
            "laws":laws,"source_records":summary,"checked_omit_well_rates":omit_well,
            "input_compact_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.json.gz"))
                                    if p.name.split(".")[0] in sources}}


def score(frozen,results):
    laws=frozen["laws"]
    counts={}
    london=euler_lotka(araujo_cycles())
    for target in (48,72):
        suffix="" if target==48 else "48"
        prefix=load(results/f"hms_vehicle_growth_prefix{suffix}.json.gz")["recordings"]
        final=load(results/f"hms_vehicle_growth_observed{target}.json.gz")["recordings"]
        methods={}
        for name,law in laws.items():
            if law["rate"] is None:
                continue
            methods[name]=law["rate"]
            if name.endswith("_complete"):
                mean=np.dot(law["times"],law["event_mass"])
                methods[name+"_mean_only"]=float(np.log(2)/mean)
        methods["London"]=london
        methods.update({"checked_omit_well_"+k:v for k,v in frozen["checked_omit_well_rates"].items()})
        cells={}
        for k,g in prefix.items():
            n,clock=g["counts"][-1],g["hours"][-1]
            true=final[k]["observed"][-1]
            lag=target-clock
            effective=np.log(true/n)/lag
            # Binary offspring at physiological lifetime T would imply 2*L_T(r)=1.
            # A smaller effective yield also captures delayed return to cycle.
            output={name:float(1/np.dot(law["event_mass"],np.exp(-effective*np.array(law["times"]))))
                    for name,law in laws.items()}
            preds={m:float(n*np.exp(r*lag)) for m,r in methods.items()}
            cells[k]={"observed":true,"origin":clock,"origin_count":n,"doubling_hours":float(np.log(2)/effective),
                      "effective_offspring":output,"predicted":preds,"signed_log2":{m:float(np.log2(p/true)) for m,p in preds.items()}}
        counts[str(target)]={"recordings":cells,"mae":{m:float(np.mean([abs(g["signed_log2"][m]) for g in cells.values()])) for m in methods}}
    daughter=load(results/"sister_clock_clemson.json.gz")
    rows=daughter["rows"]
    curves={n:np.asarray(daughter["predictions"][n]) for n in ("external_age","local_empirical_age","external_constant")}
    unsupported={}
    for name,law in laws.items():
        curves[name],missing=supported_forecasts(law,rows)
        if missing:
            unsupported[name]=missing
    curves["London"]=stage_hazard(araujo_cycles(),np.array([r["age"] for r in rows]),6.,True)
    excluded={age for ages in unsupported.values() for age in ages}
    keep=np.array([r["age"] not in excluded for r in rows])
    comparable=assess([r for r,use in zip(rows,keep) if use],{k:v[keep] for k,v in curves.items()})
    return {"Harvard":counts,"Clemson":assess(rows,curves),"Clemson_common_support":comparable,
            "unsupported_ages":unsupported}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    parser.add_argument("input",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    payload=freeze(args.input) if args.stage=="freeze" else score(load(args.input),args.results)
    save(args.output,payload)
