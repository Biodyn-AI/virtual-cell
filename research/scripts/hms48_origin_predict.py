"""Predict live-nucleus counts in the Harvard rolling MCF10A assay from a time-limited series."""
import argparse
import json
from pathlib import Path

import numpy as np

from hms48_origin import TAGGED, visible_curve
from hms48_origin_late import declining_rate
from lineage_clock import load


def checks(times,counts):
    t,c=np.asarray(times,dtype=float),np.asarray(counts,dtype=float)
    if t.ndim!=1 or c.shape!=t.shape or len(t)<3 or np.any(np.diff(t)<=0) or np.any(c<=0) or not (
            np.isfinite(t).all() and np.isfinite(c).all()):
        raise ValueError("Expected at least three increasing finite clocks and matching positive counts")
    return t,c


def predict_early(times,counts,results):
    t,c=checks(times,counts)
    if t[0]<0 or t[-1]>24:
        raise ValueError("The supported 48 h model uses observations from the first 24 hours after treatment")
    fixed=load(results/"hms48_origin_scores.json.gz")["fixed_hourly_rates"][TAGGED]
    rate=float(np.mean(list(fixed.values())))
    curve,amplitude=visible_curve(t,c,[48.],rate)
    return {"hour":48,"predicted_count":float(curve[0]),"fixed_rate_count":float(c[-1]*np.exp(rate*(48-t[-1]))),
            "fixed_assay_doubling_hours":float(np.log(2)/rate),"fitted_initial_unobserved_to_observed_ratio":amplitude}


def predict_late(times,counts):
    t,c=checks(times,counts)
    if len(t)!=3 or not 0<=t[0]<=24 or not np.array_equal(t[1:],[48.,72.]):
        raise ValueError("Use the last first-day clock, hour 48 and hour 72 to predict hour 84")
    return {"hour":84,"predicted_count":declining_rate(t[0],c[0],c[1],c[2]),"persistence_count":float(c[-1])}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("early","late"))
    p.add_argument("--hours",type=float,nargs="+",required=True)
    p.add_argument("--counts",type=float,nargs="+",required=True)
    args=p.parse_args()
    try:
        if args.mode=="early":
            x=predict_early(args.hours,args.counts,Path(__file__).resolve().parents[1]/"results")
        else:
            x=predict_late(args.hours,args.counts)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(x,indent=2))
