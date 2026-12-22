"""Predict relative MCF10A culture counts using a previously measured drug time course."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from population_arrest_transfer import DRUGS, bracket, digest, trajectories


def fit(donor):
    curves = {d:[] for d in DRUGS}
    for (drug, dose), (clock, counts) in sorted(trajectories(donor,72.+4.).items()):
        curves[drug].append([dose,clock.tolist(),counts.tolist()])
    return {"source":donor.name,"sha256":digest(donor),"curves":curves}


def forecast(model, drug, dose, endpoint, early_hour=None, treated=None, vehicle=None):
    curves = model["curves"][drug]
    if not np.isfinite(dose) or not curves[0][0] <= dose <= curves[-1][0] or endpoint not in (48,72):
        raise ValueError("Provide a dose inside donor support and a 48 h or 72 h endpoint")
    def donor_at(hour):
        valid = [(d,bracket(t, y, hour)) for d,t,y in curves]
        valid = [(d,v) for d,v in valid if v is not None]
        if not valid or not valid[0][0] <= dose <= valid[-1][0]:
            raise ValueError("Acquisition does not bracket the requested time and dose")
        x,y = np.array(valid).T
        return float(np.interp(np.log(dose),np.log(x),y))
    late = donor_at(endpoint)
    report = {"donor_log2_ratio":late, "donor_treated_over_vehicle":2.**late}
    if any(v is not None for v in (early_hour,treated,vehicle)):
        if (not all(v is not None and np.isfinite(v) for v in (early_hour,treated,vehicle))
                or not 12. <= early_hour <= 24. or min(treated,vehicle) <= 0):
            raise ValueError("Supply positive paired counts and their common time between 12 and 24 h")
        anchored = float(np.log2(treated/vehicle)) + late - donor_at(early_hour)
        report.update(day_one_adjusted_log2_ratio=anchored, day_one_adjusted_treated_over_vehicle=2.**anchored)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    f=modes.add_parser("fit")
    f.add_argument("donor",type=Path)
    f.add_argument("output",type=Path)
    q=modes.add_parser("predict")
    q.add_argument("model",type=Path)
    q.add_argument("drug",choices=tuple(DRUGS))
    q.add_argument("--dose-um",type=float,required=True)
    q.add_argument("--endpoint",type=int,choices=(48,72),default=48)
    q.add_argument("--early-hour",type=float)
    q.add_argument("--treated",type=float)
    q.add_argument("--vehicle",type=float)
    a=p.parse_args()
    if a.mode=="fit":
        write_json(a.output, fit(a.donor))
    else:
        saved=json.loads(gzip.decompress(a.model.read_bytes()))
        try:
            prediction=forecast(saved,a.drug,a.dose_um,a.endpoint,a.early_hour,a.treated,a.vehicle)
        except ValueError as problem:
            p.error(str(problem))
        print(json.dumps(prediction,indent=2,allow_nan=False))
