"""Transport dose-matched donor counts into 48-hour forecasts from a receiving first-day prefix."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from population_arrest_transfer import COLS, bracket, digest, records

TRAIN_DRUGS = ("Palbociclib", "Trametinib")
TEST_DRUGS = ("Alpelisib", "Dasatinib", "Etoposide", "Neratinib", "Taxol", "Vorinostat")
SCALES = (6.0, 12.0, 24.0, 48.0, 96.0)


def read_counts(path, agents, until):
    """Only open the numerical count fields after checking the drug and acquisition time."""
    draws = defaultdict(lambda: defaultdict(dict))
    for r in records(path, 3):
        drug = r["DrugName"]
        if drug not in agents:
            continue
        time = float(r["Time Point (hr)"])
        if time > until:
            continue
        dose = float(r["Small Mol Concentration (uM)"])
        count, control = (float(r[col]) for col in COLS)
        if dose <= 0 or min(count, control) <= 0:
            continue
        if time in draws[drug][dose]:
            raise ValueError("Expected pre-averaged dose-time rows")
        draws[drug][dose][time] = float(np.log2(count / control))
    return {
        d: {c: tuple(np.array(v) for v in zip(*sorted(s.items()))) for c, s in doses.items()}
        for d, doses in draws.items()
    }


def estimate_gain(pairs):
    cross, norm = 0.25, 0.25
    for source, recipient in pairs:
        donor = source - np.mean(source)
        observed = recipient - np.mean(recipient)
        cross += donor @ observed
        norm += donor @ donor
    return float(np.clip(cross / norm, 0, 2))


def basis(t, tau, lagged):
    response = -np.expm1(-np.asarray(t) / tau)
    return t - tau * response if lagged else response


def amplitude(x, y):
    return (x @ y) / (x @ x)


def fit_timescale(donor, lagged):
    def cost(tau):
        errors = []
        for times, contrast in donor.values():
            # Fit only the target interval of the donor.
            x = basis(times[times <= 48], tau, lagged)
            y = contrast[times <= 48]
            errors.append(np.mean((amplitude(x, y) * x - y) ** 2))
        return np.mean(errors)

    return min(SCALES, key=cost)


def predict_drug(donor, recipient):
    thresholds = {
        name: fit_timescale(donor, lag) for name, lag in (("saturating", False), ("lagged_rate", True))
    }
    pairs, late = {}, {}
    for dose, (times, contrast) in recipient.items():
        dt, dy = donor[dose]
        window = (times <= 24) & (times >= dt[0])
        times, contrast = times[window], contrast[window]
        if len(times) < 4 or times[-1] < 18 or dt[-1] < 48:
            raise ValueError("Cannot align donor and receiving first day")
        pairs[dose] = (np.interp(times, dt, dy), contrast)
        late[dose] = bracket(dt, dy, 48)
    forecast = {}
    for dose, (src, y) in pairs.items():
        # Only dose alignment requires dropping a recipient frame before the first
        # donor frame. The recipient-only baselines can use the entire first day.
        full_t, full_y = recipient[dose]
        early = full_t <= 24
        t, contrast = full_t[early], full_y[early]
        rec = t >= 12
        end = y[-1]
        target = late[dose]
        delta = target - src[-1]
        local = sorted(pairs, key=lambda c: (abs(np.log(c / dose)), c))[:3]
        pooled = estimate_gain([pairs[c] for c in local])
        robust_end = src[-1] + np.median((y - src)[-3:])
        preds = {
            "persistence": end,
            "no_effect": 0.0,
            "rate": 48 * amplitude(t, contrast),
            "recent_rate": end + (48 - t[-1]) * np.polyfit(t[rec], contrast[rec], 1)[0],
            "donor": target,
            "donor_change": end + delta,
            "median_offset": robust_end + delta,
            "gain": end + estimate_gain([pairs[dose]]) * delta,
            "nearby_gain": end + pooled * delta,
            "nearby_gain_median": robust_end + pooled * delta,
        }
        for name, lag in (("saturating", False), ("lagged_rate", True)):
            tau = thresholds[name]
            preds[name] = amplitude(basis(t, tau, lag), contrast) * basis(48.0, tau, lag)
        forecast[dose] = {k: float(v) for k, v in preds.items()}
    return forecast


def offsets(rows):
    by_drug = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for name, forecast in r["pred"].items():
            by_drug[name][r["drug"]].append(r["truth"] - forecast)
    return {
        name: float(np.mean([np.median(values) for values in drugs.values()]))
        for name, drugs in by_drug.items()
    }


def freeze(raw):
    sources = [next(raw.glob(f"Screen{idx}_*.xlsx")) for idx in (20312, 20313, 20314)]
    drugs = TRAIN_DRUGS + TEST_DRUGS
    donors = read_counts(sources[0], drugs, np.inf)
    panels = {}
    for file in sources[1:]:
        first_day = read_counts(file, drugs, 24)
        # Only the two previously evaluated drugs can contribute receiving 48 h
        # measurements to the secondary calibration. Six drugs remain fully held.
        control = read_counts(file, TRAIN_DRUGS, np.inf)
        calibrators, forecasts = [], []
        for drug in drugs:
            predictions = predict_drug(donors[drug], first_day[drug])
            for dose, pred in predictions.items():
                r = {
                    "drug": drug,
                    "dose": dose,
                    "last_prefix_h": float(first_day[drug][dose][0][-1]),
                    "pred": pred,
                }
                if drug in TRAIN_DRUGS:
                    r["truth"] = bracket(*control[drug][dose], 48)
                    calibrators.append(r)
                else:
                    forecasts.append(r)
        bias = offsets(calibrators)
        for r in forecasts:
            r["calibrated"] = {k: v + bias[k] for k, v in r["pred"].items()}
        for r in calibrators:
            other = offsets([s for s in calibrators if s["drug"] != r["drug"]])
            r["calibrated"] = {k: v + other[k] for k, v in r["pred"].items()}
        panels[file.name] = {
            "forecasts": forecasts,
            "calibration_cross_validation": calibrators,
            "offsets": bias,
        }
    return {"raw_sha256": {p.name: digest(p) for p in sources}, "panels": panels}


def errors(rows, key):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for name, p in r[key].items():
            grouped[name][r["drug"]].append(abs(r["truth"] - p))
    return {name: {drug: float(np.mean(vals)) for drug, vals in ds.items()} for name, ds in grouped.items()}


def average(rows):
    return {name: float(np.mean(list(ds.values()))) for name, ds in rows.items()}


def score(raw, frozen, sha):
    if digest(frozen) != sha:
        raise ValueError("Unexpected frozen forecasts")
    fit = load(frozen)
    panels, pooled = {}, defaultdict(lambda: defaultdict(list))
    for file, panel in fit["panels"].items():
        if digest(raw / file) != fit["raw_sha256"][file]:
            raise ValueError("Changed source")
        truth = read_counts(raw / file, TEST_DRUGS, np.inf)
        rows = panel["forecasts"]
        for r in rows:
            r["truth"] = bracket(*truth[r["drug"]][r["dose"]], 48)
            if r["truth"] is None:
                raise ValueError("Receiving 48 h is unbracketed")
        tiers = {}
        for tier in ("pred", "calibrated"):
            drugwise = errors(rows, tier)
            tiers[tier] = {
                "drug_mae": drugwise,
                "macro_mae": average(drugwise),
                "past_two_drug_leave_one_out": average(errors(panel["calibration_cross_validation"], tier)),
            }
            for name, d in drugwise.items():
                pooled[tier][name].append(np.array([d[drug] for drug in TEST_DRUGS]))
        panels[file] = {
            "tiers": tiers,
            "observed": [{k: r[k] for k in ("drug", "dose", "truth")} for r in rows],
        }
    tests = {}
    # Six held drugs allow exact enumeration of all equally probable nonparametric
    # bootstrap ordered resamples. The two runs are paired inside every drug block.
    samples = np.indices((6,) * 6).reshape(6, -1)
    for tier, model in pooled.items():
        vv = {k: np.mean(v, axis=0) for k, v in model.items()}
        best = min((k for k in vv if k != "nearby_gain"), key=lambda k: vv[k].mean())
        diff = vv[best] - vv["nearby_gain"]
        tests[tier] = {
            "macro_mae": {k: float(v.mean()) for k, v in vv.items()},
            "best_alternative": best,
            "primary_gain": float(diff.mean()),
            "drug_bootstrap_gain_ci95": np.quantile(diff[samples].mean(axis=0), [0.025, 0.975]).tolist(),
        }
    return {"frozen_sha256": sha, "panels": panels, "pooled": tests}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    fitted = freeze(a.raw) if a.mode == "freeze" else score(a.raw, a.frozen, a.sha)
    save(a.output, fitted)
    print(digest(a.output))
