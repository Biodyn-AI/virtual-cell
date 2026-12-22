"""Transfer donor-based pRB-positive fractions to separate p21 WT and null acquisitions."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np

from lineage_clock import load, save
from rb_independent_division import digest

PDF_SHA = "49645667bacd348c6fbc113abac97b647fcd9b2672dbad738fa52f7f2e6af540"


def freeze(measured, model):
    """All constants are fixed before reading the Dundee figures."""
    if digest(model) != "23c16e984f2e3822a1cd109ea8ded9ab455a82eb4bd391bbccedfd1ec0f8e032":
        raise ValueError("Wrong 48-hour mixture fit")
    values = load(model)
    outcomes = load(measured)
    predictions = {"zero":0., "Harvard24":values["calibration"]["donor_measurements"]["1.0"]["high"]}
    for site, dose in (("Min","1.0"),("Cornwell","3.0"),("Harvard","1.0")):
        predictions[site+"/measured"] = outcomes["studies"][site][dose]["observed"]["high"]
        for method, record in values["sites"][site]["forecasts"][dose].items():
            if "high" in record and method not in ("bulk/native_vehicle_floor","bulk/hill_vehicle_floor"):
                predictions[site+"/"+method] = record["high"]
    # The original pre-observation sealed scores used a different median aggregation.
    # Every percentage forecast must still match that first release to 10 decimals.
    rounded = {k:round(v,10) for k,v in predictions.items()}
    signature=hashlib.sha256(json.dumps(rounded,sort_keys=True).encode()).hexdigest()
    if signature!="d1705ebcb2bce7b5a444b307554fe46c53280ad19af0e7b768dfe8dec652edf5":
        raise ValueError("Pre-observation Dundee forecasts changed")
    return {"predictions_fraction":rounded, "pre_observation_numeric_sha256":signature, "model_sha256":digest(model), "measured_refs_sha256":digest(measured),
            "local_baselines":["last_fraction","last_two_slope_bounded","other_genotype_same_clock"]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("measured","model","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    save(a.out,freeze(a.measured,a.model))
