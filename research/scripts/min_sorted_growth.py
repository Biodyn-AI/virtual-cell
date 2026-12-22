"""Forecast p21-sorted MCF10A well counts from 24 imaging hours of a 60-hour movie."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from hms_vehicle_growth import euler_lotka
from lineage_clock import load, save
from min_mitosis_source import read_member

TARGETS = (30, 36, 42, 48, 60)
ARMS = ("high", "low")


def supported_count(times, counts, target):
    """Return an observed count or a local interpolation, including neither long gaps nor extrapolation."""
    times, counts = np.asarray(times), np.asarray(counts, dtype=float)
    valid = np.isfinite(counts) & (counts > 0)
    times, counts = times[valid], counts[valid]
    left = np.searchsorted(times, target)
    if left < len(times) and np.isclose(times[left], target, rtol=0, atol=1e-8):
        return float(counts[left])
    if left == 0 or left == len(times) or target-times[left-1] > 1+1e-8 or times[left]-target > 1+1e-8:
        return None
    return float(np.interp(target, times[left-1:left+1], counts[left-1:left+1]))


def mixture_forecast(elapsed, first, last, rate, half_time, target_ages):
    """Evolve proliferating cells and a resting pool resuming at constant rate k."""
    ages = np.r_[elapsed, target_ages]
    cycling = np.exp(rate*ages)
    resting = np.ones_like(ages)
    if half_time is not None:
        k = np.log(2)/half_time
        # Resting cells that resume at s contribute exp(rate*(t-s)) progeny.
        resting = (k*cycling+rate*np.exp(-k*ages))/(rate+k)
    fraction = float(np.clip((last/first-resting[0])/(cycling[0]-resting[0]), 0., 1.))
    population = fraction*cycling+(1-fraction)*resting
    return last*population[1:]/population[0], fraction


def prefix_forecast(times, counts, rates):
    # Slice to the observation horizon before any interpolation or missing-data decisions.
    prefix = times <= 24
    t, n = np.asarray(times)[prefix], np.asarray(counts, dtype=float)[prefix]
    valid = np.isfinite(n) & (n > 0)
    t, n = t[valid], n[valid]
    if len(t)<2 or t[0]>1 or t[-1]<23:
        return {"unsupported":"no baseline or no origin within one hour"}
    first, last = n[0], n[-1]
    elapsed = t[-1]-t[0]
    lags = np.asarray(TARGETS)-t[-1]
    predictions = {
        "constant":np.repeat(last,len(lags)), "linear":last+lags*(last-first)/elapsed,
        "exponential":last*np.exp(lags*np.log(last/first)/elapsed),
    }
    recent = supported_count(t,n,t[-1]-12)
    if recent is not None:
        predictions["recent_exponential"] = last*np.exp(lags*np.log(last/recent)/12)
    fractions = {}
    for donor,rate in rates.items():
        predictions[donor+"_cycling"] = last*np.exp(rate*lags)
        for days in (None, 6, 12, 24):
            method = donor+("_stable" if days is None else "_reentry"+str(days))
            estimates, fraction = mixture_forecast(elapsed,first,last,rate,days,lags+elapsed)
            predictions[method] = estimates
            fractions[method] = fraction
    return {"first_time":float(t[0]), "origin_time":float(t[-1]), "first":float(first), "origin":float(last),
            "fitted_initial_fractions":fractions, "predictions":{
                method:{str(h):float(v) if v>0 else None for h,v in zip(TARGETS,values)}
                for method,values in predictions.items()}}


def source_curves(raw):
    mat = loadmat(raw/"Fig1H.mat",variable_names=["xtime", "cellcount_p21high", "cellcount_p21low"])
    times = mat["xtime"].ravel()
    if not np.all(np.isfinite(times)) or min(np.diff(times))<=0:
        raise ValueError("Source clock is not strictly increasing")
    wells = {}
    for arm in ARMS:
        panel = mat["cellcount_p21"+arm]
        if panel.shape!=(5,len(times)):
            raise ValueError("Expected five recorded wells per sorting arm")
        for index,curve in enumerate(panel,1):
            wells[f"{arm}:{index}"] = curve
    return times, wells


def peer_fold(held, peers, folds):
    if held in peers or len(peers)!=len(set(peers)):
        raise ValueError("Duplicate or held well in donor set")
    if not peers or any(folds[peer] is None for peer in peers):
        return None
    return float(np.exp(np.mean([np.log(folds[peer]) for peer in peers])))


def freeze(raw):
    intervals = read_member(raw/"IMT_WT.mat")["completed_hours"]
    london = load(raw/"hms48_origin_frozen.json.gz")["hourly_growth_rates"]["London"]
    rates = {"Min_WT":float(euler_lotka(np.array(intervals))), "London":london}
    times, curves = source_curves(raw)
    wells = {key:prefix_forecast(times,n,rates) for key,n in curves.items()}
    # The source stores whole curves in one MATLAB matrix. Only prefix_forecast
    # examines ordinates. Fix the peer sets separately, before reading outcomes.
    for key,well in wells.items():
        well["peer_groups"] = {rule:[k for k in curves if k!=key and
            (k.split(":")[0]==key.split(":")[0])==(rule=="matched")]
            for rule in ("matched","opposite")}
    return {"input_sha256":{name:sha256((raw/name).read_bytes()).hexdigest() for name in
                ("Fig1H.mat","IMT_WT.mat","hms48_origin_frozen.json.gz")},
            "rates":rates,"completed_WT_intervals":len(intervals),"wells":wells}


def score(raw, lock):
    for name,digest in lock["input_sha256"].items():
        if sha256((raw/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Source changed after freeze: "+name)
    times, curves = source_curves(raw)
    by_time = {}
    wells = lock["wells"]
    for target in TARGETS:
        h = str(target)
        observed = {k:supported_count(times,curve,target) for k,curve in curves.items()}
        folds = {k:v/wells[k]["origin"] if v is not None and "origin" in wells[k] else None for k,v in observed.items()}
        rows = {}
        for key,well in wells.items():
            if "unsupported" in well or observed[key] is None:
                rows[key] = {"unsupported":well.get("unsupported","target lacks observed support")}
                continue
            pred = {m:items[h] for m,items in well["predictions"].items()}
            for rule,peers in well["peer_groups"].items():
                fold = peer_fold(key,peers,folds)
                pred["peer_"+rule] = well["origin"]*fold if fold is not None else None
            early_rate = np.log(well["origin"]/well["first"])/(well["origin_time"]-well["first_time"])
            later_rate = np.log(folds[key])/(target-well["origin_time"])
            rows[key] = {"observed":observed[key],"predictions":pred,
                "signed_log2":{m:float(np.log2(v/observed[key])) if v is not None else None for m,v in pred.items()},
                "early_fold":well["origin"]/well["first"],"later_fold":folds[key],
                "early_rate":float(early_rate),"later_rate":float(later_rate)}
        methods = sorted({m for row in rows.values() for m in row.get("signed_log2",{})})
        metrics = {}
        for method in methods:
            by_arm = {}
            for arm in ARMS:
                signed = [r["signed_log2"][method] for k,r in rows.items() if k.split(":")[0]==arm and
                          r.get("signed_log2",{}).get(method) is not None]
                by_arm[arm] = {"n":len(signed),"mae":float(np.mean(np.abs(signed))) if signed else None,
                               "bias":float(np.mean(signed)) if signed else None}
            arm_scores = [by_arm[a]["mae"] for a in ARMS]
            by_arm["mean_mae"] = float(np.mean(arm_scores)) if None not in arm_scores else None
            metrics[method] = by_arm
        by_time[h] = {"wells":rows,"metrics":metrics}
    second_day = {method:float(np.mean([by_time[str(h)]["metrics"][method]["mean_mae"] for h in TARGETS[:4]]))
                  for method in by_time["48"]["metrics"] if all(
                      by_time[str(h)]["metrics"].get(method,{}).get("mean_mae") is not None for h in TARGETS[:4])}
    return {"hours":by_time,"second_day_mean_mae":second_day}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    parser.add_argument("raw",type=Path)
    parser.add_argument("lock",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.stage=="freeze":
        save(args.lock,freeze(args.raw))
    else:
        if args.output is None:
            parser.error("score requires --output")
        summary = score(args.raw,load(args.lock))
        summary["forecast_sha256"] = sha256(args.lock.read_bytes()).hexdigest()
        save(args.output,summary)
