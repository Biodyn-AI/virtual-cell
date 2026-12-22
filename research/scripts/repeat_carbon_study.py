"""Fit on earlier isotope studies, freeze cross-lab transfer and score two new assays."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from repeat_carbon import bank, parameter_fit, rate_map


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def historical(previous):
    early = json.loads((previous / "series_inputs.json").read_text())["0"]
    end = json.loads((previous / "series_evaluation.json").read_text())
    records = []
    for key, series in early.items():
        terms = key.split("/")
        if terms[0] == "Lee" and terms[2] == "normoxia":
            other = key.replace("/normoxia/", "/hypoxia/")
            site = "Lee"
        elif "/WT/" in key:
            other = key.replace("/WT/", "/PDHA1_KO/")
            site = "Meijer"
        elif "/control/" in key:
            other = key.replace("/control/", "/doxycycline/")
            site = "Meijer"
        else:
            continue
        one = dict(zip(series["hours"], np.asarray(series["values"])[:, 0]))
        two = dict(zip(early[other]["hours"], np.asarray(early[other]["values"])[:, 0]))
        for row in end:
            if row["id"] in (key, other):
                (one if row["id"] == key else two)[float(row["horizon"])] = row[
                    "observed"
                ][0]
        times = sorted(set(one) & set(two))
        for i in range(3, len(times)):
            # Use empirical late or substantively extrapolated horizons only.
            if times[i] < times[-1] / 2:
                continue
            t = times[: i + 1]
            records.append(
                dict(
                    site=site,
                    id=key,
                    hours=t,
                    reference=[one[h] for h in t],
                    treated=[two[h] for h in t[:-1]],
                    outcome=two[t[-1]],
                )
            )
    return records


def choose(records):
    all_methods = []
    candidates = []
    for s in records:
        m, c = bank(s["hours"], s["reference"], s["treated"])
        all_methods.append(m)
        candidates.append(c)
    keys = sorted(set.intersection(*(set(m) for m in all_methods)))
    generic = [k for k in keys if k not in ("unregularized_pool",)]
    y = np.array([v["outcome"] for v in records])
    sites = np.array([v["site"] for v in records])
    unique = np.unique(sites)
    sample = np.array([1 / (len(unique) * (sites == s).sum()) for s in sites])
    loss = {
        k: float(sum(w * abs(c[k] - v) for c, v, w in zip(candidates, y, sample)))
        for k in candidates[0]
    }
    selected = min(loss, key=loss.get)
    design = np.array([[m[k] for k in generic] for m in all_methods])

    def weights(mask, reg):
        w = sample[mask] / sample[mask].sum()

        def obj(mix):
            d = design[mask] @ mix - y[mask]
            return np.sum(w * np.sqrt(d * d + 1e-8)) + reg * np.sum(mix * mix)

        fitted = minimize(
            obj,
            np.full(len(generic), 1 / len(generic)),
            method="SLSQP",
            bounds=[(0, 1)] * len(generic),
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
            options={"ftol": 1e-10, "maxiter": 300},
        )
        if not fitted.success:
            raise RuntimeError(fitted.message)
        return fitted.x / fitted.x.sum()

    penalties = {}
    for reg in (0.001, 0.01, 0.1):
        cv = np.zeros_like(y)
        for site in unique:
            held = sites == site
            cv[held] = design[held] @ weights(~held, reg)
        penalties[reg] = float(np.sum(sample * abs(cv - y)))
    w = weights(np.ones(len(y), bool), min(penalties, key=penalties.get))
    return dict(
        setting=selected,
        weights=dict(zip(generic, w.tolist())),
        historical_candidates=loss,
        generic_cv=penalties,
        cohorts={s: int(sum(sites == s)) for s in unique},
    )


def mismatched(setting, cases):
    rgen = np.random.default_rng(202612)
    penalty, atten = map(float, setting.split("/"))
    keys = sorted(cases)
    output = {}
    for i, k in enumerate(keys):
        s = cases[k]
        t = np.array(s["hours"])
        treated = 1 - np.array(s["treated"])
        possible = [
            j
            for j in range(len(keys))
            if j != i and cases[keys[j]]["hours"][-1] == t[-1]
        ]
        if not possible:
            continue
        values = []
        for j in rgen.choice(possible, min(8, len(possible)), replace=False):
            v = cases[keys[j]]
            r = 1 - np.interp(t, v["hours"], v["reference"])
            a, p = parameter_fit(r[:-1], treated, penalty)
            prediction = rate_map(r[-1], a, p) + atten * (
                treated[-1] - rate_map(r[-2], a, p)
            )
            values.append(float(1 - np.clip(prediction, 0, 1)))
        output[k] = values
    return output


def freeze(folder):
    hist = json.loads((folder / "development.json").read_text())
    fit = choose(hist)
    save(folder / "historical_fit.json", fit)
    seals = {}
    for shift in (-1, 0, 1):
        path = folder / f"inputs_{shift}.json"
        d = json.loads(path.read_text())
        out = {}
        for lab in ("citms", "lackner"):
            predictions = {}
            for name, s in d[lab].items():
                methods, candidate = bank(s["hours"], s["reference"], s["treated"])
                # If only two before-issue observations survive digitization, use the
                # same independent turnover fit for missing historical time-course heads.
                for k in fit["weights"]:
                    if k not in methods and k.startswith("previous_"):
                        methods[k] = methods["independent_turnover"]
                methods["historical_stack"] = float(
                    sum(v * methods[k] for k, v in fit["weights"].items())
                )
                methods["pool_and_rate"] = candidate[fit["setting"]]
                methods["half_pool_and_stack"] = (
                    methods["pool_and_rate"] + methods["historical_stack"]
                ) / 2
                predictions[name] = methods
            out[lab] = dict(
                estimates=predictions,
                permuted=mismatched(fit["setting"], d[lab]) if shift == 0 else {},
            )
        dest = folder / f"forecasts_{shift}.json"
        save(dest, out)
        seals[path.name] = sha(path)
        seals[dest.name] = sha(dest)
    for name in ("development.json", "historical_fit.json", "frozen_plan.md"):
        seals[name] = sha(folder / name)
    save(folder / "forecast_seal.json", seals)


def score(folder):
    for k, v in json.loads((folder / "forecast_seal.json").read_text()).items():
        if sha(folder / k) != v:
            raise ValueError(f"Forecast seal changed for {k}")
    results = {}
    for shift in (-1, 0, 1):
        inputs = json.loads((folder / f"inputs_{shift}.json").read_text())
        forecasts = json.loads((folder / f"forecasts_{shift}.json").read_text())
        truth = json.loads((folder / f"outcomes_{shift}.json").read_text())
        result = {}
        for lab in ("citms", "lackner"):
            pred = forecasts[lab]["estimates"]
            ids = sorted(set(pred) & set(truth[lab]))
            keys = sorted(set.intersection(*(set(pred[k]) for k in ids)))
            target = np.array([truth[lab][k]["treated"][-1] for k in ids])
            loss = np.abs(np.array([[pred[k][m] for k in ids] for m in keys]) - target)
            i = keys.index("pool_and_rate")
            others = np.flatnonzero(np.arange(len(keys)) != i)
            best = others[loss[others].mean(1).argmin()]
            rng = np.random.default_rng(32177)
            ix = rng.integers(len(ids), size=(5000, len(ids)))
            draws = loss[:, ix].mean(-1)
            c = draws[others].min(axis=0) - draws[i]
            groups = np.array([inputs[lab][k]["class"] for k in ids])
            omission = {
                str(g): float(
                    loss[others][:, groups != g].mean(1).min()
                    - loss[i, groups != g].mean()
                )
                for g in np.unique(groups)
            }
            perm = forecasts[lab]["permuted"]
            identity = [
                np.mean(abs(np.array(perm[k]) - v)) - loss[i, j]
                for j, (k, v) in enumerate(zip(ids, target))
                if k in perm
            ]
            result[lab] = dict(
                n=len(ids),
                methods=len(keys),
                ids=ids,
                missing=sorted(set(pred) - set(ids)),
                mae=dict(zip(keys, loss.mean(axis=1).tolist())),
                best=keys[best],
                gain=float(loss[best].mean() - loss[i].mean()),
                reselected_ci95=np.quantile(c, [0.025, 0.975]).tolist(),
                fixed_ci95=np.quantile(draws[best] - draws[i], [0.025, 0.975]).tolist(),
                leave_class_out_gain=omission,
                within_horizon_identity_penalty=(
                    float(np.mean(identity)) if identity else None
                ),
                units="metabolite averages; one cell line per study",
            )
        results[str(shift)] = result
    save(folder / "scores.json", results)
    for lab, v in results["0"].items():
        print(
            lab,
            v["n"],
            v["mae"]["pool_and_rate"],
            v["best"],
            v["mae"][v["best"]],
            v["reselected_ci95"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "freeze", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--previous", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        save(a.folder / "development.json", historical(a.previous))
    else:
        (freeze if a.stage == "freeze" else score)(a.folder)
