"""Compare p21-matched and opposite-state peer growth, allowing documented missing endpoints."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from lineage_clock import load, save
from min_sorted_growth import ARMS, TARGETS, source_curves


def peer_predictions(held, peers, folds, early_rates, lags):
    if held in peers or len(set(peers))!=len(peers):
        raise ValueError("Duplicate or held well in donor set")
    donors = [k for k in peers if folds.get(k) is not None and k in early_rates]
    if len(donors)<3:
        return donors,None,None
    increments = [np.log(folds[k])/lags[k]-early_rates[k] for k in donors]
    raw = np.exp(np.mean([np.log(folds[k]) for k in donors]))
    adjusted = np.exp((early_rates[held]+np.mean(increments))*lags[held])
    return donors,float(raw),float(adjusted)


def logistic_forecast(times, counts, targets):
    counts = np.asarray(counts,dtype=float)
    valid = (times<=24) & np.isfinite(counts) & (counts>0)
    t, n = times[valid], counts[valid]
    if len(t)<3 or t[0]>1 or t[-1]<23:
        raise ValueError("Uncovered prefix for logistic fit")
    # Parameterize by initial *net* growth and N0/K. q=0 allows exponential growth.
    def log_fold(initial_net,q,ages):
        return -np.log(q+(1-q)*np.exp(-initial_net/(1-q)*ages))
    fit = least_squares(lambda p:log_fold(*p,t-t[0])-np.log(n/n[0]),
                        [.04,.1],bounds=([0,0],[.25,.99]),gtol=1e-12,ftol=1e-12,xtol=1e-12)
    if not fit.success:
        raise ValueError("Logistic prefix fit did not converge")
    initial_net,q = fit.x
    predicted = n[-1]*np.exp(log_fold(*fit.x,np.asarray(targets)-t[0])-log_fold(*fit.x,t[-1]-t[0]))
    return predicted,float(initial_net/(1-q)),float(q)


def compare(raw, frozen, original):
    if sha256((raw/"Fig1H.mat").read_bytes()).hexdigest()!=frozen["input_sha256"]["Fig1H.mat"]:
        raise ValueError("Source changed since freeze")
    times,curves = source_curves(raw)
    logistic = {}
    early_rates = {}
    for key,well in frozen["wells"].items():
        if "origin" not in well:
            continue
        pred,r,q = logistic_forecast(times,curves[key],TARGETS)
        logistic[key] = {"intrinsic_rate":r,"initial_inverse_capacity":q,"predicted":dict(zip(map(str,TARGETS),pred))}
        early_rates[key] = np.log(well["origin"]/well["first"])/(well["origin_time"]-well["first_time"])
    by_time = {}
    for h in TARGETS:
        rows = original["hours"][str(h)]["wells"]
        folds = {k:r.get("later_fold") for k,r in rows.items()}
        lags = {k:h-frozen["wells"][k]["origin_time"] for k in early_rates}
        comparisons = {}
        for key,observed in rows.items():
            if "observed" not in observed:
                continue
            well = frozen["wells"][key]
            pred = {"logistic":float(logistic[key]["predicted"][str(h)]),
                    "linear":observed["predictions"]["linear"],"exponential":observed["predictions"]["exponential"]}
            used = {}
            for rule,peers in well["peer_groups"].items():
                donors,raw_fold,delta_fold = peer_predictions(key,peers,folds,early_rates,lags)
                used[rule] = donors
                for name,fold in (("fold",raw_fold),("rate_change",delta_fold)):
                    pred[rule+"_"+name] = well["origin"]*fold if fold is not None else None
            errors = {m:float(np.log2(n/observed["observed"])) if n is not None else None for m,n in pred.items()}
            comparisons[key] = {"donors":used,"predictions":pred,"observed":observed["observed"],"signed_log2":errors}
        metrics = {}
        for method in next(iter(comparisons.values()))["predictions"]:
            scores = {}
            for arm in ARMS:
                selected = [r["signed_log2"][method] for k,r in comparisons.items() if k.split(":")[0]==arm]
                selected = [v for v in selected if v is not None]
                scores[arm] = {"n":len(selected),"mae":float(np.mean(np.abs(selected))) if selected else None}
            pair = [scores[arm]["mae"] for arm in ARMS]
            scores["mean_mae"] = float(np.mean(pair)) if None not in pair else None
            metrics[method] = scores
        by_time[str(h)] = {"metrics":metrics,"wells":comparisons}
    return {"logistic":logistic,"hours":by_time}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","frozen","original","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    if sha256(args.frozen.read_bytes()).hexdigest()!=load(args.original)["forecast_sha256"]:
        raise ValueError("Original score belongs to another forecast lock")
    output = compare(args.raw,load(args.frozen),load(args.original))
    output["score_sha256"] = sha256(args.original.read_bytes()).hexdigest()
    save(args.output,output)
