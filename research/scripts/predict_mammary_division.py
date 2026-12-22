"""Estimate the chance of a confirmed division in the next six hours for a tracked MCF10A daughter."""
import argparse
import json
from math import exp, isfinite
from pathlib import Path

from lineage_clock import load
from rb_lineage_division import AGES
from sister_clock_transfer import FIELDS, probabilities


def forecast(donors, age, mother_cycle_hours=None, hours_since_sister_division=None, clemson_well=None):
    if age not in AGES:
        raise ValueError(f"Age since witnessed birth must be one of {AGES}")
    if mother_cycle_hours is not None and (not isfinite(mother_cycle_hours) or mother_cycle_hours <= 0):
        raise ValueError("A witnessed mother cycle must have positive finite duration")
    elapsed = hours_since_sister_division
    if elapsed is not None and (not isfinite(elapsed) or not 0 <= elapsed <= age):
        raise ValueError("Time since the sister divided must be between zero and this daughter's age")
    if clemson_well is not None and clemson_well not in FIELDS:
        raise ValueError("Unknown Clemson validation well")
    trained = donors["local"][clemson_well] if clemson_well else donors["external"]
    # These predictors only use daughter age and observable family history.
    # Boundary-based fits require a different input and are omitted here.
    fit = {**trained, "parameters": {k:v for k,v in trained["parameters"].items() if "boundary" not in k}}
    row = {"age":age, "hour":age, "arm":"full_medium", "mother_known":int(mother_cycle_hours is not None),
           "mother_lifetime_scaled":(mother_cycle_hours-20)/12 if mother_cycle_hours is not None else 0.,
           "sister_divided":int(elapsed is not None), "sister_recency":exp(-elapsed/6) if elapsed is not None else 0.}
    estimates = {k:float(v[0]) for k,v in probabilities([row], fit).items()}
    primary = "empirical_age" if clemson_well else "age"
    return {"primary_method":primary, "division_probability":estimates[primary], "endpoint":"confirmed division within the next six hours", "age_hours":age,
            "donors":f"first 48 hours of six Clemson wells excluding {clemson_well}" if clemson_well else
                     "mitogen-treated MCF10A daughters in Mohammadi et al.",
            "probabilities":estimates}

def measured_forecast(fit,age,cdk2):
    """Cross-laboratory readout for an observed daughter with a measured DHB ratio."""
    import numpy as np
    from rb_cdk2_cross_lab import interpolate
    if not isfinite(age) or not AGES[0]<=age<=AGES[-1] or not isfinite(cdk2) or cdk2<0:
        raise ValueError("Supply a witnessed age of 6–30 hours and a finite nonnegative CDK2 ratio")
    evaluated=interpolate(np.array([age]),np.array([cdk2]),fit["coefficients"])
    estimates={k:float(v[0]) for k,v in evaluated.items()}
    return {"primary_method":"age_interaction","division_probability":estimates["age_interaction"],
            "endpoint":"confirmed division within the next six hours","age_hours":age,
            "cdk2_ratio":cdk2,"donors":"Min and Spencer MCF10A cells in growth medium",
            "probabilities":estimates}


def history_forecast(model,age,cdk2,prior_cdk2):
    """Use two live DHB measurement windows ending three hours apart."""
    from daughter_reporter_history import probabilities
    if not isfinite(age) or not 6<=age<=30 or not all(isfinite(r) and r>0 for r in (cdk2,prior_cdk2)):
        raise ValueError("Supply a witnessed age of 6–30 hours and two positive, finite CDK2 ratios")
    row=dict(age=age,cdk2=cdk2,prior_cdk2=prior_cdk2,hour=0,active=False)
    estimates={k:float(v[0]) for k,v in probabilities([row],model).items()}
    return {"primary_method":"CDK2_history","division_probability":estimates["velocity"],
            "endpoint":"confirmed division within the next six hours","age_hours":age,
            "cdk2_ratio":cdk2,"prior_cdk2_ratio":prior_cdk2,"donors":"Min and Spencer MCF10A cells in growth medium",
            "probabilities":estimates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--age-hours", required=True, type=float, help="Witnessed daughter age in hours")
    parser.add_argument("--mother-cycle-hours", type=float, help="Mother's witnessed birth-to-division interval")
    parser.add_argument("--hours-since-sister-division", type=float, help="Omit if no sister division was seen")
    parser.add_argument("--clemson-well", choices=FIELDS, help="Use the other six wells as local references")
    parser.add_argument("--fit", type=Path, default=Path(__file__).resolve().parents[1]/"results/sister_clock_donors.json.gz")
    parser.add_argument("--cdk2", type=float, help="Median DHB cytoplasmic/nuclear ratio in the last observed hour")
    parser.add_argument("--cdk2-fit", type=Path, default=Path(__file__).resolve().parents[1]/"results/rb_cdk2_cross_lab_frozen.json.gz")
    parser.add_argument("--prior-cdk2",type=float,help="Median DHB ratio in the one-hour window ending three hours before this decision")
    parser.add_argument("--history-fit",type=Path,default=Path(__file__).resolve().parents[1]/"results/daughter_reporter_history_frozen.json.gz")
    args = parser.parse_args()
    if args.prior_cdk2 is not None and args.cdk2 is None:
        parser.error("--prior-cdk2 requires the current --cdk2 measurement")
    try:
        if args.cdk2 is None:
            answer=forecast(load(args.fit),args.age_hours,args.mother_cycle_hours,
                            args.hours_since_sister_division,args.clemson_well)
        else:
            if args.prior_cdk2 is None:
                answer=measured_forecast(load(args.cdk2_fit),args.age_hours,args.cdk2)
            else:
                answer=history_forecast(load(args.history_fit)["min"],args.age_hours,args.cdk2,args.prior_cdk2)
            if any(v is not None for v in (args.mother_cycle_hours,args.hours_since_sister_division,args.clemson_well)):
                answer["family_forecast"]=forecast(load(args.fit),args.age_hours,args.mother_cycle_hours,
                                                   args.hours_since_sister_division,args.clemson_well)
        print(json.dumps(answer,indent=2))
    except ValueError as exc:
        parser.error(str(exc))
