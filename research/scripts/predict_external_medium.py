"""Forecast batch-culture glucose, glutamine and lactate from early observations in mM."""
import argparse
import json
import math
from pathlib import Path

from exchange_growth_capacity import lactate_yield, substrate


def predict_medium(times, concentrations, future_hours, growth):
    """The growth rate in reciprocal hours must come from data available at forecast time."""
    if (not concentrations or len(times) < 2 or not future_hours
            or not all(math.isfinite(t) for t in [*times, *future_hours])
            or any(a >= b for a,b in zip(times,times[1:])) or min(future_hours) <= times[-1]
            or not math.isfinite(growth)):
        raise ValueError("Supply finite growth, ordered observations and at least one later prediction time")
    if any(len(v) != len(times) or not all(math.isfinite(x) and x >= 0 for x in v) for v in concentrations.values()):
        raise ValueError("Each nutrient requires one finite nonnegative concentration at every clock")
    ratio = None
    if "glucose" in concentrations and "lactate" in concentrations:
        ratio = lactate_yield(concentrations["glucose"],concentrations["lactate"])
    rows=[]
    for hour in future_hours:
        constant = {m:substrate(times,levels,hour,growth,0.) for m,levels in concentrations.items()}
        limited = {m:substrate(times,levels,hour,growth,1. if m=="glucose" else float("inf"))
                   for m,levels in concentrations.items()}
        coupled = dict(limited)
        if ratio is not None:
            consumed = concentrations["glucose"][-1]-limited["glucose"]
            coupled["lactate"] = max(0., concentrations["lactate"][-1]+ratio*consumed)
        rows.append({"hour":hour, "integrated_biomass":constant, "finite_substrate":limited, "coupled_finite":coupled})
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measurements",type=Path,help="JSON object with times_h and concentration_mM by nutrient")
    cli.add_argument("--growth-per-hour",type=float,required=True)
    cli.add_argument("--hours",type=float,nargs="+",required=True)
    args=cli.parse_args()
    early=json.loads(args.measurements.read_text())
    print(json.dumps(predict_medium(early["times_h"],early["concentration_mM"],args.hours,args.growth_per_hour),indent=2,allow_nan=False))
