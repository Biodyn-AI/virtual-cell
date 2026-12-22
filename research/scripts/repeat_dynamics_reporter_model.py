"""Fit raw reporter trajectory forecasts and matched comparators with calibration fields only."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from repeat_dynamics_study import sha


def transform(x, center, scale):
    return np.arcsinh((x - center) / scale)


def normalized_features(x, center, scale):
    f = transform(x[:, 1:].reshape(-1, 3, 2), center, scale)
    level = f[:, -1]
    slow = (level - f[:, 0]) / 2
    fast = level - f[:, 1]
    return np.column_stack((x[:, 0], level, slow, fast)), level


def local(y, z, q, k, mode):
    distance, index = (
        NearestNeighbors(n_neighbors=min(k, len(z)), n_jobs=1).fit(z).kneighbors(q)
    )
    if mode == "flat":
        return y[index].mean(1)
    # Condition on how rapidly each reference reporter trace is moving. The
    # adaptive bandwidth retains a finite risk even in sparsely sampled phases.
    bandwidth = np.maximum(distance[:, -1:] * 0.45, 0.05)
    weight = np.exp(-0.5 * (distance / bandwidth) ** 2)
    return (weight[:, :, None] * y[index]).sum(1) / weight.sum(1, keepdims=True)


def predictors(x, y, query, center, scale):
    z, current = normalized_features(x, center, scale)
    q, now = normalized_features(query, center, scale)
    # Delta responses are expressed on the same reference scale for every method.
    y = np.column_stack((y[:, 0], transform(y[:, 1:], center, scale) - current))
    scaler = StandardScaler().fit(z)
    z = scaler.transform(z)
    q = scaler.transform(q)
    mean = np.broadcast_to(y.mean(0), (len(q), 3)).copy()
    out = {"constant": mean, "persistence": np.zeros_like(mean)}
    out["velocity"] = np.column_stack(
        (mean[:, 0], 2 * (now - transform(query[:, 1:3], center, scale)) / 2)
    )
    age = np.array([0])
    level = np.array([0, 1, 2])
    for name, ids in [
        ("age_only", age),
        ("level_only", level),
        ("all", np.arange(z.shape[1])),
    ]:
        for degree in [1, 2] if name == "all" else [2]:
            phi = PolynomialFeatures(degree=degree, include_bias=False)
            a = phi.fit_transform(z[:, ids])
            b = phi.transform(q[:, ids])
            for penalty in [1.0, 16.0] if name == "all" else [4.0]:
                pred = Ridge(alpha=penalty).fit(a, y[:, 1:]).predict(b)
                if len(np.unique(y[:, 0])) > 1:
                    event = (
                        LogisticRegression(C=1 / penalty, max_iter=400)
                        .fit(a, y[:, 0])
                        .predict_proba(b)[:, 1]
                    )
                else:
                    event = mean[:, 0]
                out[f"{name}_regression_{degree}_{penalty:g}"] = np.column_stack(
                    (event, pred)
                )
    for k in (12, 48):
        out[f"neighbors_{k}"] = local(y, z, q, k, "flat")
    for leaf in (5, 20):
        out[f"trees_{leaf}"] = (
            ExtraTreesRegressor(
                n_estimators=90,
                min_samples_leaf=leaf,
                max_features=1.0,
                random_state=34,
                n_jobs=1,
            )
            .fit(z, y)
            .predict(q)
        )
    out["boosted"] = np.column_stack(
        [
            HistGradientBoostingRegressor(
                max_iter=70,
                min_samples_leaf=16,
                max_leaf_nodes=8,
                l2_regularization=1,
                random_state=13,
            )
            .fit(z, y[:, i])
            .predict(q)
            for i in range(3)
        ]
    )
    # Time since a track began can differ from cell age. Put greater weight on
    # fluorescence when matching reference trajectories across tracking regimes.
    w = np.array([0.35, 1, 1, 0.65, 0.65, 0.30, 0.30])
    unit = np.array([0.35, 1, 1])
    out["kinetic"] = np.mean(
        [local(y, z * w, q * w, k, "kernel") for k in (24, 72, 160)], axis=0
    )
    out["kinetic_ablation"] = np.mean(
        [
            local(y, z[:, level] * unit, q[:, level] * unit, k, "kernel")
            for k in (24, 72, 160)
        ],
        axis=0,
    )
    for v in out.values():
        v[:, 0] = np.clip(v[:, 0], 0, 1)
    return out


def blend(bank, y, group, keys, task):
    weights = np.array([1 / (len(set(group)) * np.sum(group == g)) for g in group])
    idx = [0] if task == 0 else [1, 2]
    predictions = np.stack([bank[k][:, idx] for k in keys], axis=-1)
    target = y[:, idx]
    initial = np.full(len(keys), 1 / len(keys))

    def cost(w):
        per = predictions @ w - target
        return float(
            np.sum(weights * (per**2).mean(1)) + 0.0002 * np.sum((w - initial) ** 2)
        )

    fit = minimize(
        cost,
        initial,
        bounds=[(0, 1)] * len(keys),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        method="SLSQP",
        options={"ftol": 1.0e-10, "maxiter": 160},
    )
    if not fit.success:
        raise ValueError(fit.message)
    w = 0.9 * fit.x + 0.1 * initial
    return w / w.sum()


def run(x, y, group, query):
    center = np.median(x[:, -2:], axis=0)
    scale = np.maximum(
        np.diff(np.percentile(x[:, -2:], [25, 75], axis=0), axis=0)[0], 1e-6
    )
    foldbank = {}
    for train, test in GroupKFold(min(4, len(set(group)))).split(x, groups=group):
        f = predictors(x[train], y[train], x[test], center, scale)
        for k, v in f.items():
            foldbank.setdefault(k, np.empty((len(x), 3)))[test] = v
    bank = predictors(x, y, query, center, scale)
    truth = np.column_stack(
        (
            y[:, 0],
            transform(y[:, 1:], center, scale) - transform(x[:, -2:], center, scale),
        )
    )
    generic = [k for k in bank if k not in ("kinetic", "kinetic_ablation")]
    for label, components in [
        ("generic_stack", generic),
        ("ablate_stack", generic + ["kinetic_ablation"]),
        ("candidate", generic + ["kinetic"]),
    ]:
        col = []
        for task, idx in [(0, [0]), (1, [1, 2])]:
            weight = blend(foldbank, truth, group, components, task)
            v = np.stack([bank[k][:, idx] for k in components], axis=-1)
            col.append(v @ weight)
        bank[label] = np.column_stack(col)
    bank["equal_mix"] = np.mean([bank[k] for k in generic + ["kinetic"]], axis=0)
    return bank, center, scale


def freeze(folder):
    record = {}
    for cohort in json.loads((folder / "reporter_cohorts.json").read_text()):
        inputs = folder / f"reporter_{cohort}_inputs.npz"
        dest = folder / f"reporter_{cohort}_forecasts.npz"
        with np.load(inputs) as d:
            y = np.column_stack((d["train_y"], d["train_future"]))
            bank, c, s = run(d["train_x"], y, d["train_group"], d["x"])
            assert all(np.isfinite(v).all() for v in bank.values())
            np.savez_compressed(
                dest,
                keys=d["keys"],
                methods=np.array(list(bank)),
                values=np.stack(list(bank.values())).astype("f4"),
                center=c,
                scale=s,
            )
        record[cohort] = dict(inputs=sha(inputs), forecasts=sha(dest))
        print(cohort, "sealed", flush=True)
    (folder / "reporter_seal.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    freeze(p.parse_args().folder)
