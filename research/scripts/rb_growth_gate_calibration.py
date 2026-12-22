"""Hold entire doses out of biochemical calibration before evaluating marker and growth forecasts."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from hms48_source_transfer import match_dose
from lineage_clock import load, save
from rb_growth_gate_model import growth_change
from rb_growth_gate_native import ASSAY_DOSES, retention
from rb_growth_gate_score import LIVE, assay_response, balanced, live_curves
from rb_independent_division import digest

ENDPOINTS = (35.5, 41, 48)


def hill(logdose, params):
    floor, log_k, slope = params
    return np.log2(floor + (1 - floor) / (1 + 10 ** (slope * (logdose - log_k))))


def fit_fold(training_doses, training_y, target_doses, curve):
    if np.intersect1d(training_doses, target_doses).size:
        raise ValueError("Held biochemical dose was supplied to fitting")
    donors, targets = np.log10(training_doses), np.log10(target_doses)
    order = np.argsort(donors)
    donors, y = donors[order], np.asarray(training_y)[order]
    x_native, y_native = curve

    def native(d):
        if np.min(d) < x_native[0] - 1e-10 or np.max(d) > x_native[-1] + 1e-10:
            raise ValueError("Effective dose outside the native simulation grid")
        return np.interp(d, x_native, y_native)

    def occupancy(d):
        return np.log2(retention(10 ** d))

    parameters = {}
    predictions = {"no_change": np.zeros(len(targets)), "interpolation": np.interp(targets, donors, y)}
    for name, response in (("native", native), ("occupancy", occupancy)):
        def objective(log_scale):
            return float(np.mean((response(donors + log_scale) - y) ** 2))
        fit = minimize_scalar(objective, bounds=(-3, 2), method="bounded", options={"xatol": 1e-10})
        if not fit.success:
            raise ValueError("Dose multiplier fit failed")
        parameters[name + "_multiplier"] = float(10 ** fit.x)
        predictions[name] = response(targets)
        predictions[name + "_scaled"] = response(targets + fit.x)
    best = least_squares(lambda p: hill(donors, p) - y, [.1, -.5, 1.],
                         bounds=([0., -3., .25], [.5, 2., 4.]), ftol=1e-12, gtol=1e-12, xtol=1e-12)
    if not best.success:
        raise ValueError("Hill fit failed")
    parameters["hill"] = dict(floor=float(best.x[0]), half_um=float(10 ** best.x[1]), slope=float(best.x[2]))
    predictions["hill"] = hill(targets, best.x)
    return dict(training_doses=sorted(map(float, training_doses)), parameters=parameters,
                log2_forecast={k: v.tolist() for k, v in predictions.items()})


def freeze(parent, dense):
    records = {r["dose"]: r for r in parent["records"] if r["drug"] == "Palbociclib"}
    doses = np.array(sorted(records))
    if not np.array_equal(doses, ASSAY_DOSES[1:]):
        raise ValueError("Molecular assay concentrations differ")
    table = dense["readings"]
    grid = np.array(sorted(float(k) for k in table if float(k) > 0))
    curve = (np.log10(grid),
             np.log2([table[str(d)]["abundance"] / table["0.0"]["abundance"] for d in grid]))
    if np.any(np.diff(curve[1]) > 1e-6):
        raise ValueError("Native RB does not decline monotonically with dose")
    measured = np.log2([records[d]["measured_pRB_ratio"] for d in doses])
    stages = {}
    folds = {"leave_one_dose": [[i] for i in range(len(doses))], "three_calibration_doses": [[1, 2, 4, 5]]}
    for stage, selections in folds.items():
        forecasts = {}
        for held in selections:
            keep = np.ones(len(doses), dtype=bool)
            keep[held] = False
            fit = fit_fold(doses[keep], measured[keep], doses[held], curve)
            for pos, i in enumerate(held):
                forecasts[str(doses[i])] = dict(
                    training_doses=fit["training_doses"], parameters=fit["parameters"],
                    predicted_log2={m: values[pos] for m, values in fit["log2_forecast"].items()})
        stages[stage] = forecasts
    return dict(stages=stages)


def score(raw, parent, calibrated):
    receivers = {str(a + 18901): live_curves(raw, a) for a in LIVE}
    f0 = parent["vehicle"]["fractions"]["pRB"][1]
    rate = parent["hourly_rate"]
    fixed = {r["dose"]: r for r in parent["records"] if r["drug"] == "Palbociclib"}
    reports = {}
    for stage, held in calibrated["stages"].items():
        molecular = {}
        for key, model in held.items():
            y = float(np.log2(fixed[float(key)]["measured_pRB_ratio"]))
            molecular[key] = dict(observed_log2=y, predicted=model["predicted_log2"])
        molecular_mae = {m: mean(abs(r["predicted"][m] - r["observed_log2"]) for r in molecular.values())
                         for m in next(iter(molecular.values()))["predicted"]}
        times = {}
        for end in ENDPOINTS:
            rows = []
            for key in held:
                dose = float(key)
                forecast = molecular[key]["predicted"]
                source = fixed[dose]
                matches = {s: match_dose(("Palbociclib", dose), g) for s, g in receivers.items()}
                if not all(matches.values()):
                    raise ValueError("Missing a required held concentration")
                live = {s: assay_response(g[matches[s]], end) for s, g in receivers.items()}
                for s, label in live.items():
                    predictions = {m: growth_change(min(1., f0 * 2**z), f0, rate, end - 24)
                                   for m, z in forecast.items()}
                    predictions.update(measured_gate=growth_change(source["fractions"]["pRB"][1], f0, rate, end - 24),
                        measured_median=growth_change(min(1., f0 * source["measured_pRB_ratio"]), f0, rate, end - 24),
                        peers=mean(v["observed"] for k, v in live.items() if k != s), prefix=label["prefix"])
                    rows.append(dict(drug="Palbociclib", dose=dose, live_dose=matches[s][1], screen=s,
                                     plate_wells=label["plate_wells"], observed=label["observed"], predictions=predictions))
            times[str(end)] = dict(summary=balanced(rows), rows=rows)
        reports[stage] = dict(molecular=molecular, molecular_mae=molecular_mae, growth=times)
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for stage, names in (("freeze", ("parent", "dense", "out")), ("score", ("raw", "parent", "fit", "out"))):
        cmd = sub.add_parser(stage)
        for name in names:
            cmd.add_argument(name, type=Path)
        if stage == "score":
            cmd.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.stage == "freeze":
        result = dict(**freeze(load(args.parent), load(args.dense)), parent_sha256=digest(args.parent),
                      dense_sha256=digest(args.dense))
    else:
        fit = load(args.fit)
        if digest(args.fit) != args.sha256 or fit["parent_sha256"] != digest(args.parent):
            cli.error("Unexpected frozen calibration or parent")
        result = dict(stages=score(args.raw, load(args.parent), fit), fit_sha256=args.sha256)
    save(args.out, result)
