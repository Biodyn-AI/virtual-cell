"""Predict median nuclear Ser807/811 pRB as a fold of vehicle under palbociclib."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load
from rb_independent_division import digest
from rb_response_model import CLOCKS, METHODS, curves, response
from rb_response_score import FIT_SHA, transfer_floor


def estimate(fit,native,dose,hour,method,target_vehicle_q05,held):
    if not .01<=dose<=10 or hour not in CLOCKS or method not in METHODS:
        raise ValueError("Use a calibrated method, 0.01–10 µM and 24, 48 or 72 h")
    model = fit["all_doses"]
    if held:
        matching=[fold for fold in fit["leave_one_dose"] if str(float(dose)) in fold["forecasts"][str(hour)]]
        if len(matching)!=1:
            raise ValueError("Held-dose inference requires an exact Harvard training dose")
        model=matching[0]
    doses=np.array(model["training_doses"])
    observed=np.array([fit["training"][str(float(x))] for x in doses])
    old_q=fit["vehicle_quantiles"]["0.05"]
    params=model["parameters"][method]
    value=float(response(method,params,[dose],curves(native)[hour],old_q,(doses,observed))[0])
    if target_vehicle_q05 is None:
        return value
    if not 0 < target_vehicle_q05 < 1 or ("floor" not in params and not method.endswith("vehicle_floor")):
        raise ValueError("Receiving vehicle q05/median requires a floor model and fraction between 0 and 1")
    old=old_q if method.endswith("vehicle_floor") else params["floor"]
    return transfer_floor(value,old,min(.99,target_vehicle_q05*old/old_q))


def gated_acute(log_fold,phase,donor_floor,receiving_low):
    """Post-restriction cells retain RB phosphorylation during this one-hour pulse."""
    if phase not in ("G1","S","G2"):
        raise ValueError("Acute phase must be G1, S or G2")
    if receiving_low is not None and not 0 < receiving_low < 1:
        raise ValueError("Untreated dim-G1 median / untreated G1 median must be between 0 and 1")
    if phase != "G1":
        return 0.
    if receiving_low is None:
        return log_fold
    return transfer_floor(log_fold,donor_floor,receiving_low)


def acute_estimate(acute,fit,method,phase,receiving_low):
    models=acute["protocols"]["fed_1h"]
    p=fit["all_doses"]["parameters"].get(method)
    if method=="complete_low_state":
        if receiving_low is None or not 0 < receiving_low < 1:
            raise ValueError("Complete low-state method requires an untreated G1 low-state ratio")
        return float(np.log2(receiving_low)) if phase=="G1" else 0.
    if p is None:
        raise ValueError("Unknown acute method")
    if method in models:
        raw=models[method]["pRB_fraction_log2_over_vehicle"]
        floor=models[method]["floor"]
    else:
        raw=fit["all_doses"]["forecasts"]["24"]["1.0"][method]
        floor=fit["vehicle_quantiles"]["0.05"] if method.endswith("vehicle_floor") else p.get("floor",0.)
    return gated_acute(raw,phase,floor,receiving_low)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dose-um",required=True,type=float)
    cli.add_argument("--hours",required=True,type=int,choices=(1,*CLOCKS))
    cli.add_argument("--method",required=True,choices=(*METHODS,"complete_low_state"))
    cli.add_argument("--target-vehicle-q05",type=float,
                     help="Mean well 5th percentile of untreated intensity divided by mean well median")
    cli.add_argument("--held-dose",action="store_true",help="Omit the corresponding Harvard concentration")
    cli.add_argument("--phase",choices=("G1","S","G2"),help="Apply the acute full-medium phase model at 1 µM and 1 h")
    cli.add_argument("--g1-low-ratio",type=float,help="Dim-state median / all-cell median in untreated G1")
    a=cli.parse_args()
    root=Path(__file__).resolve().parents[1]/"results"
    fit_path=root/"rb_response_frozen.json.gz"
    native_path=root/"rb_response_native.json.gz"
    if digest(fit_path)!=FIT_SHA:
        cli.error("Calibration file checksum differs")
    fit=load(fit_path)
    if digest(native_path)!=fit["native_sha256"]:
        cli.error("Native RB trajectories checksum differs")
    try:
        if a.hours==1:
            from rb_response_acute_score import ACUTE_SHA
            path=root/"rb_response_acute_frozen.json.gz"
            if a.dose_um!=1. or not a.phase or a.held_dose or a.target_vehicle_q05 is not None:
                raise ValueError("Acute rules require 1 µM and a phase; use --g1-low-ratio for the optional reference")
            if digest(path)!=ACUTE_SHA:
                raise ValueError("Acute forecasts checksum differs")
            reported=acute_estimate(load(path),fit,a.method,a.phase,a.g1_low_ratio)
        else:
            if a.phase or a.g1_low_ratio is not None:
                raise ValueError("Phase conditioning applies at 1 h")
            reported=estimate(fit,load(native_path),a.dose_um,a.hours,a.method,a.target_vehicle_q05,a.held_dose)
    except ValueError as exc:
        cli.error(str(exc))
    print(json.dumps({"method":a.method,"dose_um":a.dose_um,"hours":a.hours,
                      "pRB_over_vehicle":2**reported,"log2_pRB_over_vehicle":reported,
                      "target_vehicle_q05":a.target_vehicle_q05,"held_dose":a.held_dose,
                      "phase":a.phase,"g1_low_ratio":a.g1_low_ratio,
                      "measurement":("phospho_to_total_RB" if a.hours==1 else "phospho_RB_intensity")},sort_keys=True))
