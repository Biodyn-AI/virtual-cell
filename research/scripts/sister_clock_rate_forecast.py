"""Forecast confirmed daily mammary-cell divisions from lineage age and strictly preceding counts."""
import argparse
from pathlib import Path

import numpy as np

from lfct_spatial_model import digest
from lineage_clock import load, save


PRIOR_EXPOSURE = 96.0  # One cell-day in quarter-hour observations.
WINDOWS = {1:"2_to_3", 2:"3_to_4"}


def pooled(rows):
    exposures=np.sum([r["exposure_steps"] for r in rows],axis=0,dtype=float)
    events=np.sum([r["divisions_by_age"] for r in rows],axis=0,dtype=float)
    if exposures.sum()<=0 or np.any(events>exposures):
        raise ValueError("Invalid donor exposure or split count")
    overall=events.sum()/exposures.sum()
    return overall,(events+PRIOR_EXPOSURE*overall)/(exposures+PRIOR_EXPOSURE)


def shares(row):
    exposure=np.asarray(row["exposure_steps"],dtype=float)
    return exposure/exposure.sum()


def predict_counts(exposures, rates):
    return {s:{m:float(np.dot(n,v)) for m,v in rates.items()} for s,n in exposures.items()}


def forecast(last, old_donors, last_donors):
    exposure=np.asarray(last["exposure_steps"],dtype=float)
    events=np.asarray(last["divisions_by_age"],dtype=float)
    scale=last["end_count"]/last["start_count"]
    old_global, old_age=pooled(old_donors)
    donor_global, donor_age=pooled(last_donors)
    retained=(events+PRIOR_EXPOSURE*donor_age)/(exposure+PRIOR_EXPOSURE)
    retained_global=(events.sum()+PRIOR_EXPOSURE*donor_global)/(exposure.sum()+PRIOR_EXPOSURE)
    constant=np.ones_like(exposure)
    rates={"previous_overall":constant*(events.sum()/exposure.sum()),
           "shrunk_overall":constant*retained_global,"previous_age":retained,
           "donor_overall":constant*donor_global,"donor_age":donor_age,
           "trend_overall":constant*np.clip(retained_global+donor_global-old_global,0,1),
           "trend_age":np.clip(retained+donor_age-old_age,0,1)}
    # Repeat only the change in age mix already observed in the other wells.
    # Preserve the same total forecast exposure as the count-scaled comparison.
    shift=np.mean([shares(r)-shares(s) for r,s in zip(last_donors,old_donors)],axis=0)
    projected_mix=np.maximum(0.,shares(last)+shift)
    projected_mix/=projected_mix.sum()
    exposures={"unchanged":exposure,"count_scaled":scale*exposure,"donor_mix":scale*exposure.sum()*projected_mix}
    return {"rates":{m:v.tolist() for m,v in rates.items()},
            "projected_exposure":{m:v.tolist() for m,v in exposures.items()},"predictions":predict_counts(exposures,rates)}


def freeze(ledger):
    fields=ledger["fields"]
    if len(fields)<3 or len(set(ledger["well_ids"].values()))!=len(fields):
        raise ValueError("Require at least three distinct physical wells")
    frozen={}
    for j,window in WINDOWS.items():
        records={}
        for key,lifetime in fields.items():
            donors=sorted(k for k in fields if k!=key)
            records[key]=forecast(lifetime[j],[fields[k][j-1] for k in donors],[fields[k][j] for k in donors])
            records[key]["donors"]=donors
        frozen[window]=records
    return frozen


def peers(last, prior_donors, target_donors, held):
    previous_global, previous_age=pooled(prior_donors)
    next_global, next_age=pooled(target_donors)
    base=held["rates"]
    rates={"peer_overall_change":np.clip(np.array(base["shrunk_overall"])+next_global-previous_global,0,1),
           "peer_age_change":np.clip(np.array(base["previous_age"])+next_age-previous_age,0,1)}
    folds=[(r["divisions"]+.5)/(p["divisions"]+.5) for r,p in zip(target_donors,prior_donors)]
    donor_count=max(0.,(last["divisions"]+.5)*np.exp(np.median(np.log(folds)))-.5)
    return {"rates":{m:v.tolist() for m,v in rates.items()},"median_peer_count":float(donor_count)}


def evaluate(ledger, frozen):
    details,summary={},{}
    fields=ledger["fields"]
    for j,window in WINDOWS.items():
        rows={}
        for k,held in frozen[window].items():
            donors=held["donors"]
            if set(donors)!=set(fields)-{k}:
                raise ValueError("Fold contains the receiving field or omits an eligible donor")
            target=fields[k][j+1]
            other=peers(fields[k][j],[fields[d][j] for d in donors],[fields[d][j+1] for d in donors],held)
            # This tier measures rate error with the actual receiving exposure.
            # Keep it separate from all real forecasts made at the start of the day.
            conditional=predict_counts({"actual_exposure":target["exposure_steps"]},{**held["rates"],**other["rates"]})
            peer_counts=predict_counts(held["projected_exposure"],other["rates"])
            estimates={s:{**pred,**peer_counts[s]} for s,pred in held["predictions"].items()}
            estimates.update(conditional, peer_counts={"median_next_count_ratio":other["median_peer_count"]})
            rows[k]={"observed":target["divisions"],"actual_cell_hours":target["tracked_cell_hours"],
                     "predictions":estimates}
        details[window]=rows
        groups={}
        for scheme,methods in next(iter(rows.values()))["predictions"].items():
            groups[scheme]={}
            for method in methods:
                p=np.array([r["predictions"][scheme][method] for r in rows.values()])
                y=np.array([r["observed"] for r in rows.values()])
                groups[scheme][method]={"mae":float(np.abs(p-y).mean()),"bias":float((p-y).mean()),
                                        "log2_mae":float(np.abs(np.log2((p+.5)/(y+.5))).mean())}
        summary[window]=groups
    names=list(WINDOWS.values())
    combined={scheme:{m:float(np.mean([summary[w][scheme][m]["mae"] for w in names])) for m in measures}
              for scheme,measures in summary[names[0]].items()}
    return {"fields":details,"per_transition":summary,"combined_mae":combined}


def score(ledger, frozen):
    result=evaluate(ledger,frozen)
    sensitivity={}
    for k in ledger["fields"]:
        reduced={"fields":{d:v for d,v in ledger["fields"].items() if d!=k},
                 "well_ids":{d:v for d,v in ledger["well_ids"].items() if d!=k}}
        recomputed=evaluate(reduced,freeze(reduced))
        sensitivity[k]=recomputed["combined_mae"]
    result["leave_entire_well_out_recomputed"]=sensitivity
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["freeze","score"])
    parser.add_argument("ledger",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--sha256")
    args=parser.parse_args()
    ledger=load(args.ledger)
    if args.mode=="freeze":
        payload={"ledger_sha256":digest(args.ledger),"implementation_sha256":digest(Path(__file__)),
                 "plan_sha256":digest(Path(__file__).resolve().parents[1]/"docs/SISTER_CLOCK_RATE_PLAN.md"),
                 "windows":freeze(ledger)}
    else:
        if not args.frozen or digest(args.frozen)!=args.sha256:
            parser.error("Supply the registered frozen file and its SHA-256")
        registered=load(args.frozen)
        if registered["ledger_sha256"]!=digest(args.ledger) or registered["implementation_sha256"]!=digest(Path(__file__)):
            raise ValueError("Source ledger or forecast specification changed")
        payload=score(ledger,registered["windows"])
        payload["forecast_sha256"]=args.sha256
    save(args.output,payload)
    print(digest(args.output))
