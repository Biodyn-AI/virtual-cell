"""Compare RB chemistry, response scale and preparation dispersion on the same growth outcomes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import ndtr, ndtri

from rb_phase import RB, pools, percent


def load(folder, filename):
    with gzip.open(folder / filename, "rt") as f:
        return json.load(f)


def ensemble_read(values, anchors, observed):
    # A common log-normal width and threshold apply across all five preconditions.
    x, a = np.log(values), np.log(anchors)
    target = np.array(observed) / 100
    center = np.mean(a)
    width = np.std(a)
    if width < 1.e-10:
        raise ValueError("No measurable ensemble response")
    a = (a - center) / width
    x = (x - center) / width
    def estimate(params, xx):
        return np.mean(ndtr(params[0] + params[1] * xx), axis=-1)
    fit = least_squares(lambda p: estimate(p, a) - target, [np.mean(ndtri(target)), 1.],
                        bounds=([-100,-100],[100,100]), gtol=1.e-13, ftol=1.e-13, xtol=1.e-13)
    return estimate(fit.x, x) * 100, {"slope":float(fit.x[1] / width), "intercept":float(fit.x[0] - center * fit.x[1] / width),
                                     "fitted_percent":(estimate(fit.x,a)*100).tolist()}


def record(x, obs):
    return {"predicted_percent":np.asarray(x).tolist(),"mae_pp":float(np.mean(abs(x - obs)))}


def diagnostics(rows, hours, labels):
    output = {}
    for arm,r in zip(labels, rows):
        stats = {}
        for name in ("Mb","Me","Ma","Md","E2F"):
            trace = np.array(r[name])
            peaks, _ = find_peaks(trace, prominence=np.ptp(trace) * .1)
            stats[name] = {"peak_hours":[hours[i] for i in peaks], "low":float(min(trace)), "high":float(max(trace))}
        selected = [hours.index(h) for h in (0,24,48,72)]
        stats["pools_at_0_24_48_72"] = {k: np.array(v)[selected].tolist() for k,v in {**pools(r),**{k:r[k] for k in RB}}.items()}
        output[arm] = stats
    return output


def score_worster(folder):
    measured = json.loads((folder / "worster_prb_observations.json").read_text())["percent_pRb_positive"]
    old = json.loads((folder / "rb_late_scores.json").read_text())
    measured24 = np.array([measured["none"][0], measured["IGF1"][0], measured["none"][-1]])
    y = np.array(old["observed_percent"])
    arms = old["arms"]
    result = {"observed_percent": y.tolist(), "original_MAE":old["mae_pp"], "arms":arms, "variants":{}}
    age_series = {}
    ages = (36,42,48,54,60)
    for age in ages:
        runs = {a:load(folder,f"rb_phase_fed_{age}_{a}.json.gz") for a in ("none","IGF1")}
        hours = runs["none"]["hours"]
        age_series[age] = [runs["none"]["curves"]["0.0"],runs["IGF1"]["curves"]["0.0"],runs["none"]["curves"]["20.0"]]
    ix, jx = hours.index(24), hours.index(48)
    models = {"original":age_series[48]}
    for variant in ("measured","bound_only","free_only"):
        run = load(folder,f"rb_phase_turnover_{variant}_worster_min.json.gz")
        models[variant] = [run["curves"][arm] for arm in arms]
    for key, rows in models.items():
        projection = {}
        for signal in pools(rows[0]):
            curves = np.stack([pools(r)[signal] for r in rows])
            for window in (0,12):
                # Retrospective averaging over the prior clock window uses no later samples.
                a = curves[:,ix] if not window else np.trapezoid(curves[:,ix-24:ix+1], dx=.5, axis=1) / 12
                b = curves[:,jx] if not window else np.trapezoid(curves[:,jx-24:jx+1], dx=.5, axis=1) / 12
                for link in ("affine","clipped","lognormal"):
                    name = f"{signal}/{link}/mean_{window}h"
                    pred = percent(b, a[[0,2]], measured24[[0,2]], link)
                    prev = percent(a, a[[0,2]], measured24[[0,2]], link)
                    clock_adjusted = percent(b, b[[0,2]], measured24[[0,2]], link)
                    projection[name] = {**record(pred,y), "predicted24":prev.tolist(),
                                        "model_24_persistence":record(prev,y),
                                        "conditional_24_change":record(measured24 + pred - prev,y),
                                        "time_matched_anchors":record(clock_adjusted,y),
                                        "anchor_direction": 'increasing' if a[2] > a[0] else 'decreasing'}
        result["variants"][key] = {"scores":projection, "trajectory":diagnostics(rows, hours, arms)}
    ensemble = {}
    for signal in pools(age_series[48][0]):
        curves = np.stack([[pools(r)[signal] for r in age_series[n]] for n in ages],axis=1)
        a, b = curves[:,:,ix], curves[:,:,jx]
        pred, fit = ensemble_read(b, a[[0,2]], measured24[[0,2]])
        prev, _ = ensemble_read(a, a[[0,2]], measured24[[0,2]])
        ensemble[signal] = {**record(pred,y), "model_24_persistence":record(prev,y), "calibration":fit,
                            "min_to_max_at_48h":np.array([b.min(axis=1), b.max(axis=1)]).T.tolist()}
    result["five_pretreatment_ages_lognormal"] = ensemble
    return result


def alternative_forecasts(folder):
    y = json.loads((folder / "worster_prb_observations.json").read_text())["percent_pRb_positive"]
    transfer = {}
    for var in ("measured","bound_only","free_only"):
        run = load(folder,f"rb_phase_turnover_{var}_worster_min.json.gz")
        hours, arms = run["hours"], run["curves"]
        out = {}
        for name, curve in arms.items():
            for clock in (24,48,72):
                t = hours.index(clock)
                m = pools(curve)
                row = {"molecular":{s: float(v[t]) for s,v in m.items()}}
                for high_name, high_arm in (("none","EGF"),("insulin","full")):
                    yy = [y["none"][0], y[high_name][-1]]
                    for signal, link in (("S807_811","lognormal"),("old_fraction","affine"),
                                         ("S807_811_fraction","lognormal"),("S780","lognormal")):
                        anchor = [pools(arms[a])[signal][hours.index(24)] for a in ("vehicle",high_arm)]
                        row[f"{high_name}_{signal}_{link}"] = float(percent(m[signal][t],anchor,yy,link))
                    anchor = [pools(arms[a])["S807_811"][t] for a in ("vehicle","full")]
                    row[high_name + "_clock_referenced"] = float(percent(m["S807_811"][t],anchor,yy,"lognormal"))
                out.setdefault(name,{})[str(clock)] = row
        transfer[var] = out
    return transfer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("worster","min"))
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    report = score_worster(args.folder) if args.task == "worster" else alternative_forecasts(args.folder)
    args.output.write_bytes(gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(),mtime=0))
