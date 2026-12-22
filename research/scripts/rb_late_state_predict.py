"""Predict late pRB quantiles in a new assay using vehicle and independently arrested wells."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load
from rb_late_state import DOSES, QUANTILES, average_features, distribution, features, gate, interpolate_doses, mixed, reference_level, weight_model
from rb_response_model import curves


def predict(dose, reference, fit, native, method):
    if not DOSES[0] <= dose <= DOSES[-1]:
        raise ValueError("Dose must lie within the 0.01–10 µM Harvard calibration")
    states={}
    reference_median=None
    for name in ("vehicle","arrested"):
        wells=list(reference[name].values())
        if not wells or any(not len(v) or np.any(np.asarray(v)<=0) or not np.isfinite(v).all() for v in wells):
            raise ValueError("Reference wells need positive finite linear pRB intensities")
        logs=[np.log2(v) for v in wells]
        states[name]=[distribution([well]) for well in logs]
        if name=="vehicle":
            reference_median,cutoff=reference_level(logs),gate(distribution(logs))
    if method=="measured":
        weight=interpolate_doses(dose,fit["weights"])
    elif method in ("complete","vehicle"):
        weight=float(method=="vehicle")
    else:
        weight=float(weight_model(method,fit["fits"][method],[dose],curves(native)[48])[0])
    estimates=[features(mixed(lo,hi,weight),cutoff,reference_median) for lo in states["arrested"] for hi in states["vehicle"]]
    result=average_features(estimates)
    return {"dose_uM":dose,"hours":48,"method":method,"vehicle_like_mixture_fraction":weight,
            "high_fraction":float(np.clip(result["high"],0,1)),"quantiles":QUANTILES.tolist(),
            "pRB_over_vehicle_median":np.exp2(result["quantiles"]).tolist()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("references",type=Path,help='JSON with vehicle and arrested maps of physical wells to arrays of linear pRB intensity')
    p.add_argument("--dose-um",type=float,required=True)
    p.add_argument("--method",choices=("native","hill","occupancy","measured","complete","vehicle"),default="native")
    a=p.parse_args()
    prior=Path(__file__).resolve().parents[1]/"results"
    print(json.dumps(predict(a.dose_um,json.loads(a.references.read_text()),load(prior/"rb_late_state_frozen.json.gz")["calibration"],
                            load(prior/"rb_response_native.json.gz"),a.method),sort_keys=True))
