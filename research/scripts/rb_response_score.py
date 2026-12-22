"""Score fixed 24 h dose calibrations against independent growth and late pRB data."""
import argparse
import json
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from rb_external_min import fields
from rb_growth_gate_calibration import score as score_growth
from rb_independent_division import digest
from rb_independent_epitope import source
from rb_response_model import FROZEN_SHA as GATE_SHA, signal_floor, vehicle_summaries

FIT_SHA = "c257e50f9c4166183fa1271cf8ab3eaef2fc3258e1fa812a0d24382d9a47cb66"
MIN_SHA = {"min":"a072548fa1d712184a2ea6a9f3411b66c87bdf22fbc8cb698805fca73dd99b94",
           "inhibitors":"658039f602bb5fe04920346e0b800dccae440c3c4e108cb1a23cf3e1c1b51638"}


def transfer_floor(log_fold,old,new):
    """Undo the donor observation map before applying the receiving vehicle floor."""
    latent = (2**log_fold-old)/(1-old)
    if not (0 <= old < 1 and 0 <= new < 1 and latent >= -1e-10):
        raise ValueError("Invalid floor or underlying signal")
    return float(np.log2(signal_floor(max(0.,latent),new)))


def fluorescence_summary(wells):
    linear = {key:np.asarray(values,dtype=float) for key,values in wells.items()}
    if not linear or any(not len(v) or np.any(v<=0) or not np.isfinite(v).all() for v in linear.values()):
        raise ValueError("Expected positive fluorescence values for each acquisition")
    medians = {k:float(np.median(v)) for k,v in linear.items()}
    return {"mean_well_median":float(np.mean(list(medians.values()))),
            "geometric_well_median":float(np.exp2(np.mean(np.log2(list(medians.values()))))),
            "well_counts":{k:len(v) for k,v in linear.items()}, "well_medians":medians,
            "quantiles_over_median":vehicle_summaries(list(linear.values()))}


def min_measurements(raw,prior):
    # Earlier readers checked each individual acquisition; reuse their exact checksums.
    for key,expected in MIN_SHA.items():
        if digest(prior/f"rb_external_{key}_scores.json") != expected:
            raise ValueError("Changed source file inventory")
    old = json.loads((prior/"rb_external_min_scores.json").read_bytes())["field_sha256"]
    drugs = json.loads((prior/"rb_external_inhibitors_scores.json").read_bytes())["raw_field_sha256"]
    names = {"DMSO":("Control",old["control"]), "withdrawal":("SerumStarvation",old["withdrawal"]),
             "MEKi":("Meki",drugs["Meki"]), "CDK46i":("CDK46i",drugs["CDK46i"])}
    summary = {}
    for arm,(folder,expected) in names.items():
        by_well,sha = fields(raw/folder)
        if sha != expected:
            raise ValueError(f"Min acquisition identity changed for {arm}")
        summary[arm] = fluorescence_summary({w:np.exp2(np.concatenate(v)) for w,v in by_well.items()})
    return summary


def independent(fit,dose,measurements):
    study = {k:float(np.log2(v["mean_well_median"]/measurements["DMSO"]["mean_well_median"]))
             for k,v in measurements.items()}
    model = fit["all_doses"]
    forecast = model["forecasts"]["48"][str(dose)].copy()
    # Empirical methods here have the same calibration doses as the mechanism.
    training = fit["training"]
    closest = min(training,key=lambda d:abs(np.log(float(d)/dose)))
    forecast["closest_measured_24h"] = training[closest]
    forecast.update({"persist24_"+k:v for k,v in model["forecasts"]["24"][str(dose)].items()
                     if k.startswith("native")})
    # These additional arrest-condition controls have receiving-lab information.
    forecast.update({f"receiving_{arm}":study[arm] for arm in ("withdrawal","MEKi")})
    treated = study["CDK46i"]
    vehicle_q = measurements["DMSO"]["quantiles_over_median"]
    old_q = fit["vehicle_quantiles"]["0.05"]
    for method in ("native_vehicle_floor","hill_vehicle_floor","native_floor","native_flexible",
                   "native_mono","native_two_mono","hill","unit_hill"):
        fixed = method.endswith("vehicle_floor")
        old = old_q if fixed else model["parameters"][method]["floor"]
        for q in ("0.01","0.05","0.1"):
            new = min(.99,vehicle_q[q] * (1. if fixed else old/old_q))
            forecast[method+"_target_q"+q] = transfer_floor(forecast[method],old,new)
    return dict(dose_um=dose,hour=48,observed_log2=study,observations=measurements,
                closest_harvard_dose=float(closest),forecasts=forecast,
                abs_error_log2={k:abs(v-treated) for k,v in forecast.items()})


def score(fit_path,raw,min_raw,cornwell,prior):
    gate = prior/"rb_growth_gate_frozen.json.gz"
    if digest(fit_path) != FIT_SHA or digest(gate) != GATE_SHA:
        raise ValueError("Unexpected calibration or growth gate")
    fit = load(fit_path)
    folds = {stage:{dose:{"predicted_log2":values} for fold in fit[stage]
                    for dose,values in fold["forecasts"]["24"].items()}
             for stage in ("leave_one_dose","three_calibration_doses")}
    cornwell_measurements = {arm:fluorescence_summary({"reported_cells":np.exp2(arr[:,1])})
                             for arm,arr in source(cornwell).items()}
    return dict(forecast_sha256=FIT_SHA,harvard=score_growth(raw,load(gate),{"stages":folds}),
                min_wild_type=independent(fit,1.,min_measurements(min_raw,prior)),
                cornwell_p21_null=independent(fit,3.,cornwell_measurements))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("fit","raw","min","cornwell","prior","out"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    save(a.out,score(a.fit,a.raw,a.min,a.cornwell,a.prior))
