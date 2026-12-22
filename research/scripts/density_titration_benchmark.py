"""Freeze density-growth forecasts by information budget and score the two Harvard series."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from density_titration_growth import fit_capacity, forecast_density, interpolate_dose, transfer_density


def summarize(predictions, measured):
    scores = {}
    for method, values in predictions.items():
        diff = np.asarray(values)-measured
        absolute_log = np.abs(np.log2(np.asarray(values)/measured))
        scores[method] = {"log2_mae":float(absolute_log.mean()), "count_mae":float(np.abs(diff).mean()),
                          "per_condition_log2_mae":absolute_log.reshape(-1,measured.shape[-1]).mean(0).tolist()}
    return scores


def freeze(reference, baseline):
    seeds = np.asarray(reference["seeds"])
    if baseline["measurement"] != "baseline" or baseline["seeds"] != reference["seeds"]:
        raise ValueError("The receiving benchmark requires only paired pre-exposure counts at registered densities")
    reference_versions = {}
    external_versions = {}
    for version in ("counts", "manuscript_counts"):
        counts=np.asarray(reference[version])
        internal = {}
        for target in (2,3,4):
            for budget in ("future","concurrent"):
                rows = [forecast_density(seeds,counts,index,target,budget) for index in range(len(seeds))]
                internal[f"{budget}_day{target}"]={key:[row[key] for row in rows] for key in rows[0]}
        external = {}
        for start in (0,1):
            rows = [transfer_density(counts,receiving,start) for receiving in np.asarray(baseline["counts"])]
            external[f"day{start}_to_day{start+3}"] = {
                key:[row[key].tolist() for row in rows] for key in rows[0]}
        reference_versions[version]=internal
        external_versions[version]=external
    return {"seeds":seeds.tolist(), "replicates":baseline["replicates"],
            "internal_predictions":reference_versions,"transport_predictions":external_versions}


def evaluate(reference, baseline, endpoint, frozen):
    if endpoint["measurement"]!="endpoint" or endpoint["source_sha256"]!=baseline["source_sha256"]:
        raise ValueError("The held endpoint must match the pre-exposure source")
    if endpoint["replicates"]!=frozen["replicates"] or endpoint["seeds"]!=frozen["seeds"]:
        raise ValueError("The held endpoint is from a different set of plates or concentrations")
    observed=np.asarray(endpoint["counts"])
    starts=np.asarray(baseline["counts"])
    seeds=np.asarray(reference["seeds"])
    folds=observed/starts
    peer = np.array([starts[i]*np.exp(np.median(np.log(np.delete(folds,i,axis=0)),axis=0))
                     for i in range(len(starts))])
    # Within-plate interpolation uses the other densities' outcomes. Other-
    # replicate transfer at the identical density excludes the receiving plate.
    comparators={"other_replicates_same_density":peer}
    for key,extend in (("nearest_endpoint",False),("extend_slope",True)):
        predictions = np.empty_like(observed)
        for i in range(len(starts)):
            for j,seed in enumerate(seeds):
                donors=np.arange(len(seeds))!=j
                predictions[i,j]=starts[i,j]*interpolate_dose(seeds[donors],folds[i,donors],seed,extend)
        comparators["other_densities_fold_"+key]=predictions
    report={"external_reference_scores":summarize(comparators,observed), "reference_versions":{}}
    for version, by_day in frozen["internal_predictions"].items():
        counts=np.asarray(reference[version])
        internal={}
        for group, estimates in by_day.items():
            target=int(group[-1])
            internal[group]=summarize(estimates,counts[:,target])
        external={key:summarize(values,observed) for key,values in frozen["transport_predictions"][version].items()}
        cap,rates=fit_capacity(counts,per_interval=True)
        report["reference_versions"][version]={"internal":internal,"external":external,
             "capacity_reference_nuclei":float(cap),"interval_rates_daily":rates.tolist()}
    return report


def load(path):
    return json.loads(path.read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","score"))
    p.add_argument("figure",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--endpoint",type=Path)
    p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    inputs=[a.figure,a.baseline]
    if a.mode=="freeze":
        if a.endpoint or a.frozen:
            p.error("Freezing only accepts the reference and the receiving baseline")
        report=freeze(load(a.figure),load(a.baseline))
    else:
        if not (a.frozen and a.endpoint):
            p.error("Scoring requires the frozen forecasts and held endpoint")
        frozen=load(a.frozen)
        if any(frozen["inputs"][f.name]!=sha256(f.read_bytes()).hexdigest() for f in inputs):
            raise ValueError("Frozen source mismatch")
        report=evaluate(load(a.figure),load(a.baseline),load(a.endpoint),frozen)
        inputs.extend((a.frozen,a.endpoint))
    report["inputs"]={f.name:sha256(f.read_bytes()).hexdigest() for f in inputs}
    a.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
