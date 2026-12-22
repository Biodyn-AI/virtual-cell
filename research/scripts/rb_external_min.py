"""Test native RB prevalence after growth-factor loss and recovery in Min and Spencer."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import logsumexp

GROUP = {"control":"Control", "withdrawal":"SerumStarvation", "release":"SerumStarvationRelease"}
CLOCKS = {"control":48, "withdrawal":48, "release":72}
NATIVE_SHA = "19c970f49444f59339bb150196683f875f602369db8243a84bb7c13943e04a03"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cutoffs(values):
    # The receiving treatment distributions cannot influence either cutoff.
    x = np.asarray(values, dtype=float)
    if len(x) < 10 or not np.isfinite(x).all() or x.min() == x.max():
        raise ValueError("A finite nonconstant control distribution is required")
    lo, hi = np.quantile(x,[.001,.999])
    counts, edges = np.histogram(np.clip(x,lo,hi),bins=256,range=(lo,hi))
    centers = (edges[:-1]+edges[1:])/2
    weight = counts.cumsum()[:-1]
    first = (counts*centers).cumsum()[:-1]
    total = np.dot(counts, centers)
    other = len(x)-weight
    valid = (weight>0)&(other>0)
    between = np.zeros_like(first)
    between[valid] = weight[valid]*other[valid]*(first[valid]/weight[valid]-(total-first[valid])/other[valid])**2
    ties = np.flatnonzero(between == between.max())
    otsu = float(np.mean(edges[ties+1]))
    # Deterministic two-normal sensitivity. A small floor avoids singular fits.
    centers = np.quantile(x,[.15,.85])
    variances = np.repeat(np.var(x)/2,2)
    mixing = np.array([.5,.5])
    for _ in range(300):
        log_scores = np.log(mixing) - .5*np.log(variances) - .5*(x[:,None]-centers)**2/variances
        shares = np.exp(log_scores - logsumexp(log_scores,axis=1)[:,None])
        mass = shares.sum(axis=0)
        if np.any(mass < 1.):
            raise ValueError("Unidentified mixture component")
        proposed = (shares*x[:,None]).sum(axis=0)/mass
        variances = np.maximum((shares*(x[:,None]-proposed)**2).sum(axis=0)/mass,1.e-6)
        mixing = mass/len(x)
        delta = np.max(abs(proposed-centers))
        centers = proposed
        if delta < 1.e-7:
            break
    return {"otsu":otsu,"mixture":float(np.mean(centers))}


def fields(folder):
    group = defaultdict(list)
    member_sha = {}
    for path in sorted(folder.glob("*_IF.mat")):
        well_row, well_column, _, _ = path.stem.split("_")
        cells = loadmat(path, simplify_cells=True)["cells"]
        if isinstance(cells, dict):
            cells = [cells]
        values = np.array([c["fitc_nuc_median"] for c in cells])
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"Missing fluorescence: {path}")
        group[f"{well_row}_{well_column}"].append(np.log2(np.maximum(values,1.)))
        member_sha[path.name] = sha(path)
    if not group or not all(len(v)==9 for v in group.values()):
        raise ValueError(f"Expected nine fields per well in {folder}")
    return group, member_sha


def summarize(wells, cutoff):
    percents, counts = {}, {}
    for well, field_values in wells.items():
        all_values = np.concatenate(field_values)
        percents[well] = float(100 * np.mean(all_values > cutoff))
        counts[well] = int(len(all_values))
    return {"mean_well_percent":float(np.mean(list(percents.values()))), "per_well_percent":percents,
            "per_well_cells":counts, "cells":sum(counts.values())}


def freeze(results):
    p = results/"rb_phase_min_frozen.json.gz"
    if sha(p) != NATIVE_SHA:
        raise ValueError("Unexpected RB simulations")
    forecasts = json.loads(gzip.decompress(p.read_bytes()))["forecasts"]
    donor = json.loads((results/"worster_prb_observations.json").read_text())["percent_pRb_positive"]
    low, high = donor["none"][0], donor["insulin"][-1]
    late = json.loads((results/"rb_late_scores.json").read_text())["observed_percent"][0]
    methods = {"donor_24h_transfer":[high, low, high], "donor_48h_low_transfer":[high, late, high],
               "ideal_arrest_return":[high,0.,high], "full_control_persistence":[high]*3}
    matched = {m:[high,high] for m in methods}
    for name in ("none_S807_811_lognormal","none_old_fraction_affine","insulin_S807_811_lognormal",
                 "none_S807_811_fraction_lognormal","none_clock_referenced"):
        methods[name] = [forecasts[g][str(h)][name] for g,h in CLOCKS.items()]
        matched[name] = [forecasts["control"]["48"][name],forecasts["control"]["72"][name]]
    methods["old_affine_bounded"] = np.clip(methods["none_old_fraction_affine"],0,100).tolist()
    matched["old_affine_bounded"] = np.clip(matched["none_old_fraction_affine"],0,100).tolist()
    return {"condition_order":list(GROUP), "predicted_percent":methods, "matched_control_percent":matched,
            "native_sha256":NATIVE_SHA, "plan_sha256":sha(results.parent/"docs/RB_EXTERNAL_TRANSFER_PLAN.md"),
            "donor_source_sha256":{filename:sha(results/filename) for filename in
                                   ("worster_prb_observations.json","rb_late_scores.json")}}


def score(root, frozen, expected):
    if sha(frozen) != expected:
        raise ValueError("Predictions changed")
    fit = json.loads(frozen.read_text())
    measurements, sources = {}, {}
    for arm, folder in GROUP.items():
        measurements[arm], sources[arm] = fields(root/folder)
    if [len(measurements[a]) for a in GROUP] != [4,2,2]:
        raise ValueError("Wrong receiving wells")
    pooled_control = np.concatenate([value for vs in measurements["control"].values() for value in vs])
    cut = cutoffs(pooled_control)
    summaries = {}
    for threshold, value in cut.items():
        observed = {arm:summarize(wells,value) for arm,wells in measurements.items()}
        target = np.array([observed[k]["mean_well_percent"] for k in GROUP])
        outcome = {}
        for method, predictions in fit["predicted_percent"].items():
            raw = np.array(predictions)
            conditional = raw[1:] - fit["matched_control_percent"][method] + target[0]
            if method == "ideal_arrest_return":
                # The ideal-arrest floor refers to absolute zero, independent of the full-control baseline.
                conditional = np.array([0.,target[0]])
            outcome[method] = {"abs_MAE_pp":float(np.mean(abs(target-raw))),
                               "abs_response_MAE_pp":float(np.mean(abs(target[1:]-raw[1:]))),
                               "conditioned_percent":conditional.tolist(),
                               "conditioned_MAE_pp":float(np.mean(abs(target[1:]-conditional)))}
        summaries[threshold] = {"cutoff_log2":value,"conditions":observed,"scores":outcome}
    return {"outcomes":summaries, "frozen_sha256":expected,"field_sha256":sources,
            "log2_signal_deciles":{arm:np.quantile(np.concatenate([f for values in wells.values() for f in values]),
                                                  np.linspace(0,1,11)).tolist() for arm,wells in measurements.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","score"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--forecast",type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.mode == "score" and not (args.forecast and args.sha256):
        parser.error("Supply the recorded forecast and its SHA256")
    report = freeze(args.folder) if args.mode == "freeze" else score(args.folder,args.forecast,args.sha256)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
