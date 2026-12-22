"""Read the released mammalian RB turnover forecasts for sustained 1 µM palbociclib."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def forecast(model, hour):
    grid = model["hours"]
    if not np.isfinite(hour) or not grid[0] <= hour <= grid[-1]:
        raise ValueError(f"Forecast requires an hour in [{grid[0]}, {grid[-1]}]")
    mapping = {"all_cycling_switch":"all_cycling_hard_switch",
               "donor_population_switch":"hard_switch_lag_0h",
               "kinase_driven_12h_delay":"kinase_lag_12h"}
    return {k:float(np.interp(hour, grid, model["curves"][v])) for k,v in mapping.items()}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecast",type=Path)
    p.add_argument("--hour",type=float,required=True)
    a=p.parse_args()
    try:
        estimates=forecast(json.loads(gzip.decompress(a.forecast.read_bytes())),a.hour)
    except ValueError as error:
        p.error(str(error))
    print(json.dumps({"hour":a.hour,"total_RB_over_baseline":estimates},indent=2,allow_nan=False))
