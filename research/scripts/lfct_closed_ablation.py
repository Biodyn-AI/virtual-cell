"""Compare closed MCF10A cohorts under the same phase, rate and density information."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from lfct_growth_model import araujo_cycles, exposures, fit, history, project, step_table
from lineage_clock import load, save


def closed_field(field, targets):
    obs = history(field)
    n = obs["counts"]
    dt = np.diff(obs["hours"])
    step = .25
    if abs(obs["hours"][-1]-24) > 1.e-6:
        raise ValueError("Expected a 24 h prefix")
    bins = int(np.ceil(max(targets)/step))+4
    initial = np.zeros((2,bins))
    for born, age in obs["present"]:
        initial[int(born), int(round(age/step))] += 1
    native = step_table(step,bins)
    own_rows = exposures(obs)
    native_mult, native_slope = fit([own_rows])
    native_constant, _ = fit([own_rows], 0.)
    # Keep the memoryless law, priors and per-step probability identical to
    # the previously frozen memoryless model. Only remove boundary turnover.
    stable_rate = brentq(lambda r: np.exp(-r*araujo_cycles()).mean()-.5, .00001, 1)
    base = np.full_like(native, -np.expm1(-step*stable_rate))
    flat_rows = [(relative, np.full(len(probs), -np.expm1(-stable_rate*span)), events)
                 for (relative,probs,events),span in zip(own_rows,dt)]
    flat_mult, flat_slope = fit([flat_rows])
    flat_constant, _ = fit([flat_rows], 0.)
    empirical_rate = obs["division"].sum()/np.dot(n[:-1],dt)
    empirical = np.full_like(native, -np.expm1(-step*empirical_rate))
    models = [
        ("phase_density_closed",native,native_mult[0],native_slope),
        ("memoryless_density_closed",base,flat_mult[0],flat_slope),
        ("phase_calibrated_closed",native,native_constant[0],0),
        ("memoryless_calibrated_closed",base,flat_constant[0],0),
        ("empirical_division_only_closed",empirical,1,0),
        ("phase_unadjusted_closed",native,1,0),
        ("memoryless_unadjusted_closed",base,1,0)]
    return {name:project(initial,law,step,np.asarray(targets)-24,mult,b,0.,0.).tolist()
            for name,law,mult,b in models}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(prefix):
    source = load(prefix)
    if any(max(f["hours"])>24.000001 for f in source["fields"].values()):
        raise ValueError("Forecast input contains future observations")
    return {"model_sha256":digest(Path(__file__)), "original_code_sha256":digest(Path(__file__).with_name("lfct_growth_model.py")),
            "prefix_sha256":digest(prefix), "hours":source["target_hours"],
            "fields":{key:closed_field(field,source["target_hours"]) for key,field in source["fields"].items()}}


def paired(actual, primary, alternative):
    gain = np.abs(np.log2(alternative/actual))-np.abs(np.log2(primary/actual))
    # Resample whole wells, preserving each field's collection of four clocks.
    rng = np.random.default_rng(50377)
    draws = rng.integers(0,len(gain),(50000,len(gain)))
    resampling = np.mean(gain[draws],axis=1)
    return {"late_log2_gains":gain[:,-1].tolist(), "mean_late_log2_gain":float(gain[:,-1].mean()),
            "better_wells":int(np.sum(gain[:,-1]>1.e-10)),
            "late_gain_interval":np.quantile(resampling[:,-1],[.025,.975]).tolist(),
            "mean_all_log2_gain":float(gain.mean()),"all_gain_interval":np.quantile(resampling.mean(1),[.025,.975]).tolist(),
            "leave_one_well_out_late_gain":[float(np.delete(gain[:,-1],i).mean()) for i in range(len(gain))] if len(gain)>1 else []}


def evaluate(frozen, original, observed, median):
    candidate, prior, opened = [load(p) for p in (frozen,original,observed)]
    if candidate["prefix_sha256"]!=prior["source_sha256"]:
        raise ValueError("The ablation uses a different receiver prefix")
    if candidate["original_code_sha256"] != prior["model_sha256"]:
        raise ValueError("The donor phase model changed")
    fields = sorted(candidate["fields"])
    actual = np.array([opened["fields"][f]["observed"] for f in fields],dtype=float)
    curves = {k:np.array([candidate["fields"][f][k] for f in fields]) for k in candidate["fields"][fields[0]]}
    original_closed = np.array([prior["fields"][f]["predictions"]["Araujo_prefix_density_closed"] for f in fields])
    if not np.allclose(curves["phase_density_closed"],original_closed,rtol=0,atol=1.e-10):
        raise ValueError("The staged closed positive control changed")
    curves["phase_density_open"] = np.array([prior["fields"][f]["predictions"]["Araujo_prefix_density_flows"] for f in fields])
    if median:
        empirical = load(median)
        curves["other_well_median"] = np.array([empirical["fields"][f]["outputs"]["same_condition_median_ratio"]["forecasts"] for f in fields])
    rows = {}
    for k,v in curves.items():
        error = abs(actual-v)
        logs = abs(np.log2(v/actual))
        rows[k] = {"counts":v.tolist(), "late_log2_mae":float(logs[:,-1].mean()),"late_mae":float(error[:,-1].mean()),
                   "all_log2_mae":float(logs.mean()),"all_mae":float(error.mean()),
                   "paired_vs_phase_closed":paired(actual,original_closed,v)}
    return {"forecast_sha256":digest(frozen),"original_sha256":digest(original),"outcomes_sha256":digest(observed),
            "empirical_sha256":digest(median) if median else None,"fields":fields,"observed":actual.tolist(),"scores":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="task",required=True)
    fr=sub.add_parser("freeze");fr.add_argument("prefix",type=Path);fr.add_argument("output",type=Path)
    sc=sub.add_parser("score")
    for name in ("freeze","original","observed","output"):
        sc.add_argument(name,type=Path)
    sc.add_argument("--median",type=Path)
    args=p.parse_args()
    payload=freeze(args.prefix) if args.task=="freeze" else evaluate(args.freeze,args.original,args.observed,args.median)
    save(args.output,payload)
    print(digest(args.output))
