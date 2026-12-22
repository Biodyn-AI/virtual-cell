"""Fit clocks for post-G1 survivors using matched calibration fields and online peer history."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from repeat_dynamics_study import sha


def features(x, median):
    age, g1, peer, n = x.T
    # A peer estimate from one completed neighboring cell is unstable.
    shrunk = np.where(
        n > 0, (np.log(np.maximum(0.1, peer)) - np.log(median)) * n / (n + 3), 0
    )
    return np.column_stack((age, np.log(np.maximum(0.1, g1)), shrunk, np.log1p(n)))


def stage_clock(train, y, q, mode):
    entry = train[:, 0] == 0
    lengths = y[entry]
    mid = np.median(lengths)
    z = features(train, mid)
    v = features(q, mid)
    # Estimate prior-phase coupling from witnessed cycles. Estimate peer coupling
    # once per completed cycle at entry to avoid length bias from repeated visits.
    co = Ridge(alpha=8).fit(z[entry, 1:3], np.log(lengths)).coef_
    co = np.clip(co, [-0.6, 0], [0.6, 1])
    co[1] = 0.5 * (co[1] + 0.35)
    if mode == "age":
        co[:] = 0
    if mode == "no_g1":
        co[0] = 0
    if mode == "no_peers":
        co[1] = 0
    residual = lengths / np.exp(z[entry, 1:3] @ co)
    # Smooth the event-time distribution over small duration measurement errors.
    residual = np.ravel(residual[:, None] * np.array([0.88, 0.96, 1.0, 1.04, 1.12]))
    out = []
    for row in v:
        durations = residual * np.exp(row[1:3] @ co)
        available = durations[durations > row[0]] - row[0]
        if len(available) == 0:
            available = np.maximum(0.5, durations * 0.15)
        out.append([np.median(available), np.mean(available <= 4)])
    return np.asarray(out)


def bank(x, y, query):
    median = np.median(y[x[:, 0] == 0])
    z = features(x, median)
    q = features(query, median)
    scale = StandardScaler().fit(z)
    z = scale.transform(z)
    q = scale.transform(q)
    outcome = (y <= 4).astype(float)
    targets = np.column_stack((y, outcome))
    constant = np.tile([np.median(y), np.mean(outcome)], (len(q), 1))
    out = {"constant": constant}
    for mode in ("age", "full", "no_g1", "no_peers"):
        out["clock_" + mode] = stage_clock(x, y, query, mode)
    for k in (12, 48):
        ix = (
            NearestNeighbors(n_neighbors=min(k, len(x)))
            .fit(z)
            .kneighbors(q, return_distance=False)
        )
        out[f"neighbors_{k}"] = np.column_stack(
            (np.median(y[ix], axis=1), outcome[ix].mean(1))
        )
    for alpha in (1.0, 12.0):
        ma = Ridge(alpha=alpha).fit(z, np.log(y)).predict(q)
        p = (
            LogisticRegression(C=1 / alpha, max_iter=400)
            .fit(z, outcome)
            .predict_proba(q)[:, 1]
            if np.ptp(outcome) > 0
            else constant[:, 1]
        )
        out[f"regression_{alpha:g}"] = np.column_stack((np.exp(np.clip(ma, -4, 8)), p))
    for leaf in (4, 16):
        out[f"trees_{leaf}"] = (
            ExtraTreesRegressor(
                n_estimators=90, min_samples_leaf=leaf, random_state=34, n_jobs=1
            )
            .fit(z, targets)
            .predict(q)
        )

    def boost(response, loss):
        return (
            HistGradientBoostingRegressor(
                loss=loss,
                max_iter=60,
                max_leaf_nodes=6,
                min_samples_leaf=10,
                l2_regularization=1,
                random_state=19,
            )
            .fit(z, response)
            .predict(q)
        )

    out["boosted"] = np.column_stack(
        (boost(y, "absolute_error"), np.clip(boost(outcome, "squared_error"), 0, 1))
    )
    return out


def fit(x, y, field, query):
    foldbank = {}
    for train, test in GroupKFold(min(4, len(set(field)))).split(x, groups=field):
        for k, v in bank(x[train], y[train], x[test]).items():
            foldbank.setdefault(k, np.empty((len(x), 2)))[test] = v
    out = bank(x, y, query)
    generic = [
        k for k in out if k not in ("clock_full", "clock_no_g1", "clock_no_peers")
    ]
    a = np.array([1 / (len(set(field)) * np.sum(field == f)) for f in field])
    for name, components in [
        ("generic_stack", generic),
        ("ablate_g1", generic + ["clock_no_g1"]),
        ("ablate_peers", generic + ["clock_no_peers"]),
        ("candidate", generic + ["clock_full"]),
    ]:
        pred = []
        for i in [0, 1]:
            response = y if i == 0 else (y <= 4)
            matrix = np.column_stack([foldbank[k][:, i] for k in components])
            prior = np.full(len(components), 1 / len(components))

            def cost(w):
                diff = matrix @ w - response
                losses = np.abs(diff) / max(1, np.median(y)) if i == 0 else diff**2
                return float(np.sum(a * losses) + 0.0001 * np.sum((w - prior) ** 2))

            opt = minimize(
                cost,
                prior,
                bounds=[(0, 1)] * len(components),
                constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                method="SLSQP",
                options={"ftol": 1.0e-8, "maxiter": 240},
            )
            if not opt.success:
                raise ValueError(opt.message)
            w = 0.85 * opt.x + 0.15 * prior
            pred.append(np.column_stack([out[k][:, i] for k in components]) @ w)
        out[name] = np.column_stack(pred)
    out["equal_mix"] = np.mean([out[k] for k in generic + ["clock_full"]], axis=0)
    return out


def freeze(folder):
    seal = {}
    for cohort in json.loads((folder / "interval_cohorts.json").read_text()):
        inputs = folder / f"interval_{cohort}_inputs.npz"
        dest = folder / f"interval_{cohort}_forecasts.npz"
        with np.load(inputs) as z:
            p = fit(z["train_x"], z["train_y"], z["train_field"], z["x"])
            assert all(np.isfinite(v).all() for v in p.values())
            np.savez_compressed(
                dest,
                keys=z["keys"],
                methods=np.array(list(p)),
                values=np.stack(list(p.values())).astype("f4"),
            )
        seal[cohort] = dict(inputs=sha(inputs), forecasts=sha(dest))
        print(cohort, "sealed", flush=True)
    (folder / "interval_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    freeze(p.parse_args().folder)
