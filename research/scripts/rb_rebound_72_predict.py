"""Return 72-hour Harvard palbociclib forecasts or interpolate from two same-plate anchor doses."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load
from rb_rebound_72_compounds import calibrate


def interpolate(doses, early, endpoints, q):
    doses, early, endpoints = (np.asarray(v, dtype=float) for v in (doses,early,endpoints))
    if doses.ndim != 1 or len(doses)<3 or not np.isfinite(doses).all() or min(doses)<=0 or np.any(np.diff(doses)<=0):
        raise ValueError("Provide at least three strictly increasing positive finite doses")
    if early.shape != doses.shape or endpoints.shape != (2,):
        raise ValueError("Supply one early fraction per dose and two late endpoint fractions")
    fractions = np.concatenate((early, endpoints, [q]))
    if not np.isfinite(fractions).all() or np.any((fractions<0)|(fractions>1)):
        raise ValueError("Inputs must be finite fractions in [0,1]")
    return {m:v.tolist() for m,v in calibrate(doses,early,endpoints,1-q).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    blind = sub.add_parser("blind",help="Use the saved 24- or 48-hour calibration at the seven tested doses")
    blind.add_argument("--origin",type=int,choices=(24,48),required=True)
    blind.add_argument("--quantile",type=float,choices=(.1,.25,.5),default=.25)
    blind.add_argument("--frozen",type=Path,default=Path(__file__).resolve().parents[1]/"results/rb_rebound_72_frozen.json.gz")
    anchor = sub.add_parser("anchor",help="Supply an early dose profile and two later treated measurements")
    anchor.add_argument("--doses",type=float,nargs="+",required=True)
    anchor.add_argument("--early",type=float,nargs="+",required=True)
    anchor.add_argument("--endpoints",type=float,nargs=2,required=True)
    anchor.add_argument("--quantile",type=float,default=.25)
    args = parser.parse_args()
    if args.mode == "blind":
        frozen = load(args.frozen)
        curves = frozen["predictions"][str(args.quantile)]
        forecasts = curves["24_to_72"] if args.origin==24 else curves["48_to_72"][str(frozen["registered_rounds"]["48"])]
        output = {"doses":frozen["doses"], "predictions":forecasts}
    else:
        try:
            forecasts = interpolate(args.doses,args.early,args.endpoints,args.quantile)
        except ValueError as exc:
            parser.error(str(exc))
        output = {"doses":args.doses, "predictions":forecasts}
    print(json.dumps(output, allow_nan=False, sort_keys=True))
