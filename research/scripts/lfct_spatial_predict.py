"""Estimate the next 15-minute fate of a tracked nucleus from its age and position in a microscope field."""
import argparse
import json
from pathlib import Path

import numpy as np

from lfct_spatial_continuous import fitted_probs
from lineage_clock import load


def predict_cell(release, hours, born, distance, outward_um=None, held_field=None):
    if (not np.isfinite(hours) or not 0<=hours<=96 or abs(hours*4-round(hours*4))>1.e-8
            or not np.isfinite(distance) or distance<0 or (outward_um is not None and not np.isfinite(outward_um))):
        raise ValueError("Use a nonnegative edge distance and a measured age from 0 to 96 h in quarter-hour increments")
    models = release["fields"]
    if held_field is not None:
        if held_field not in models:
            raise ValueError("Unknown held field")
        models = {held_field:models[held_field]}
    method = "edge_stage" if outward_um is None else "edge_stage_motion"
    motion = 0. if outward_um is None else np.tanh(outward_um/5.)
    probs = [fitted_probs(row["fine"],method,np.asarray(distance),np.asarray(motion),
                          np.asarray(int(born)),np.asarray(round(hours*4))) for row in models.values()]
    division, ending = np.mean(probs,axis=0)
    return {"division":float(division),"unresolved_ending":float(ending),"continuation":float(1-division-ending)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--age-hours",required=True,type=float,help="Time since observed birth, or elapsed time since first seen")
    p.add_argument("--known-birth",action="store_true",help="The first observation was a documented daughter")
    p.add_argument("--distance-um",required=True,type=float,help="Physical distance from nuclear center to the closest field side")
    p.add_argument("--outward-um",type=float,help="Signed reduction in edge distance during the previous 15 min")
    p.add_argument("--held-field",help="Use the coefficients fitted with this training field excluded")
    p.add_argument("--release",type=Path,default=Path(__file__).resolve().parents[1]/"results/lfct_spatial/lfct_spatial_day4_frozen.json.gz")
    args=p.parse_args()
    try:
        values=predict_cell(load(args.release),args.age_hours,args.known_birth,args.distance_um,args.outward_um,args.held_field)
    except ValueError as error:
        p.error(str(error))
    print(json.dumps(values,indent=2,allow_nan=False))
