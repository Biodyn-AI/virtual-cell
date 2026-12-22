"""Fit equal-input rate, dose-coupled and machine-learning forecasts on old screens."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_drug_dynamics_data import FIELDS


def design(z):
    x = z["prefix"]
    n = len(x)
    clock = float(z["cutoff"])
    times = np.linspace(0, clock, 9)
    self12 = (x[:, -1] - np.array([np.interp(clock - 12, times, p) for p in x])) * 2
    self24 = x[:, -1] - np.array([np.interp(clock - 24, times, p) for p in x])
    preceding = (
        np.array(
            [
                np.interp(clock - 12, times, p) - np.interp(clock - 24, times, p)
                for p in x
            ]
        )
        * 2
    )
    first = x[:, 4] - x[:, 0]
    last = x[:, -1] - x[:, 4]
    bins = defaultdict(list)
    vehicles = defaultdict(list)
    for i, (site, plate, line, drug, dose) in enumerate(
        zip(*(z[k] for k in FIELDS[:5]))
    ):
        bins[site, plate, line, drug].append(i)
        if dose == 0:
            vehicles[site, plate, line].append(i)
    neighbor = self12.copy()
    same = self12.copy()
    near24 = self24.copy()
    peer_acc = self12 - preceding
    ctrl = self24.copy()
    rank = np.zeros(n)
    plate_mean = self24.copy()
    for code, ii in bins.items():
        ids = np.asarray(ii)
        d = z["dose"][ids]
        unique = np.unique(d)
        observed_ctrl = vehicles[code[:3]]
        if observed_ctrl:
            ctrl[ids] = np.median(self24[observed_ctrl])
        else:
            ctrl[ids] = np.median(self24[ids[d == min(d)]])
        plate_mean[ids] = np.median(self24[ids])
        for j, dose in enumerate(unique):
            group = ids[d == dose]
            other = [u for u in (j - 1, j + 1) if 0 <= u < len(unique)]
            peers = ids[np.isin(d, unique[other])] if other else group
            same[group] = np.median(self12[group])
            neighbor[group] = np.median(self12[peers])
            near24[group] = np.median(self24[peers])
            peer_acc[group] = np.median((self12 - preceding)[peers])
            rank[group] = j / max(1, len(unique) - 1)
    # A finite holding capacity implies slowing proportional to recent growth, even if the absolute object scale changes.
    damp = np.clip(
        np.divide(last, first, out=np.ones(n), where=np.abs(first) > 0.08), 0, 1.4
    )
    capacity = self24 * np.where(first * last > 0, damp, 1.0)
    no_peer = np.column_stack(
        [x[:, -1], x[:, 0], x - x[:, :1], self12, self24, preceding, capacity]
    )
    dynamics = np.column_stack(
        [
            x[:, -1],
            self12,
            self24,
            self12 - preceding,
            neighbor - self12,
            near24 - self24,
            peer_acc,
            same - self12,
            ctrl - self24,
            rank,
            plate_mean - self24,
            capacity - self24,
        ]
    )
    common = np.column_stack(
        [
            no_peer,
            dynamics[:, 4:],
            np.log10(np.maximum(z["dose"], 1e-8)),
            (z["dose"] == 0).astype(float),
        ]
    )
    return dict(
        X=common,
        self_X=no_peer,
        dynamics=dynamics,
        self12=self12,
        self24=self24,
        preceding=preceding,
        neighbor12=neighbor,
        near24=near24,
        same=same,
        ctrl=ctrl,
        capacity=capacity,
        rank=rank,
        prefix=x,
        clock=clock,
    )


def fit_rules(v):
    x = v["prefix"]
    clock = v["clock"]
    recent = v["self12"]
    old = v["preceding"]
    full = v["self24"]
    arithmetic = np.maximum(
        2 ** x[:, -1] + (2 ** x[:, -1] - 2 ** (x[:, -1] - full)),
        2 ** x[:, -1] * 0.015625,
    )
    return {
        "persistence": np.zeros(len(x)),
        "recent_12h": recent,
        "recent_24h": full,
        "full_log_linear": (x[:, -1] - x[:, 0]) * 24 / clock,
        "linear_object_count": np.log2(arithmetic) - x[:, -1],
        "decaying_acceleration": recent + 0.5 * (recent - old),
        "capacity_prefix": v["capacity"],
        "neighbor_only": v["near24"],
        "same_dose_mean": v["same"],
        "neighbor_half": 0.5 * (v["near24"] + full),
        "recent_control_half": 0.5 * (v["ctrl"] + full),
    }


def training_rows(z, valid, limit):
    # Equalize historical screens and drug/plate groups before limiting the calibration budget.
    chosen = []
    sites = np.unique(z["site"][valid])
    for s in sites:
        ids = np.flatnonzero(valid & (z["site"] == s))
        keys = defaultdict(list)
        for i in ids:
            keys[(z["plate"][i], z["drug"][i])].append(i)
        rng = np.random.default_rng(8149)
        groups = list(keys)
        rng.shuffle(groups)
        for k in groups:
            rng.shuffle(keys[k])
        rows = []
        while len(rows) < limit // len(sites) and groups:
            for k in list(groups):
                rows.append(keys[k].pop())
                if not keys[k]:
                    groups.remove(k)
                if len(rows) >= limit // len(sites):
                    break
        chosen.extend(rows)
    return np.array(chosen)


def fit_procedures(v, y, train, q):
    out = fit_rules(q)
    old = fit_rules(v)

    def predict(model, key, prior=None):
        target = y[train] if prior is None else y[train] - old[prior][train]
        model.fit(v[key][train], target)
        fitted = model.predict(q[key])
        return fitted if prior is None else fitted + out[prior]

    for alpha in (1.0, 32.0):
        for label, key, prior in (
            ("ridge", "X", None),
            ("ridge_local", "self_X", None),
            ("coupled_rate", "dynamics", "recent_24h"),
            ("uncoupled_rate", "self_X", "recent_24h"),
        ):
            out[f"{label}_{alpha:g}"] = predict(
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)), key, prior
            )
    for leaf in (7, 25):
        out[f"boosted_{leaf}"] = predict(
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=leaf,
                random_state=9701,
            ),
            "X",
        )
        out[f"boosted_residual_{leaf}"] = predict(
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=leaf,
                random_state=9701,
            ),
            "X",
            "recent_24h",
        )
    out["extra_trees"] = predict(
        ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=5, n_jobs=1, random_state=9701
        ),
        "X",
    )
    for k in (8, 32):
        out[f"nearest_{k}"] = predict(
            make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(n_neighbors=min(k, len(train)), weights="distance"),
            ),
            "X",
        )
    out["project_coupled_half"] = (out["coupled_rate_32"] + out["recent_24h"]) / 2
    out["project_capacity_half"] = (
        out["capacity_prefix"] + out["boosted_residual_25"]
    ) / 2
    out["project_rate_tree_half"] = (
        out["coupled_rate_32"] + out["boosted_residual_25"]
    ) / 2
    out["boosted_no_dose"] = predict(
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            random_state=9701,
        ),
        "self_X",
        "recent_24h",
    )
    out["uncoupled_half"] = (out["uncoupled_rate_32"] + out["recent_24h"]) / 2
    out["no_dose_capacity_half"] = (out["capacity_prefix"] + out["boosted_no_dose"]) / 2
    out["project_without_dose"] = (
        out["uncoupled_rate_32"] + out["boosted_no_dose"]
    ) / 2
    return out


def subset(v, m):
    return {k: x[m] if isinstance(x, np.ndarray) else x for k, x in v.items()}


def panel_mean(z, ids, loss):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, e in zip(ids, loss):
        groups[z["plate"][i], z["line"][i]][z["drug"][i]][z["dose"][i]].append(e)
    return float(
        np.mean(
            [
                np.mean(
                    [
                        np.mean([np.mean(q) for q in dose.values()])
                        for dose in drugs.values()
                    ]
                )
                for drugs in groups.values()
            ]
        )
    )


def select(root):
    # Only historic screen-omitted 48→72-hour scores select the common procedure for all issue times.
    with np.load(root / "development/history_48.npz") as archive:
        z = {name: archive[name] for name in archive.files}
        v = design(z)
        y = z["actual"]
        valid = (z["dose"] > 0) & np.isfinite(y)
        scores = {}
        for site in np.unique(z["site"][valid]):
            train = training_rows(z, valid & (z["site"] != site), 1024)
            ids = np.flatnonzero(valid & (z["site"] == site))
            forecasts = fit_procedures(v, y, train, subset(v, ids))
            scores[site] = {
                k: panel_mean(z, ids, np.abs(a - y[ids])) for k, a in forecasts.items()
            }
    names = [
        "coupled_rate_1",
        "coupled_rate_32",
        "project_coupled_half",
        "project_capacity_half",
        "project_rate_tree_half",
    ]

    def score(name):
        relative = [s[name] / min(s.values()) for s in scores.values()]
        return max(relative), sum(relative) / len(relative), name

    nominee = min(names, key=score)
    (root / "development/choice.json").write_text(
        json.dumps(
            {
                "selected": nominee,
                "historical_48h": scores,
                "candidate_order": sorted(names, key=score),
            },
            indent=2,
        )
        + "\n"
    )


def fit(root, clock):
    with (
        np.load(root / "development" / f"history_{clock}.npz") as archive,
        np.load(root / f"prefix_{clock}.npz") as test,
    ):
        z = {name: archive[name] for name in archive.files}
        v = design(z)
        q = design({name: test[name] for name in test.files})
        y = z["actual"]
        ids = training_rows(z, np.isfinite(y) & (z["dose"] > 0), 1024)
        pred = fit_procedures(v, y, ids, q)
        np.savez_compressed(
            root / f"found_inputs_{clock}.npz",
            train_X=v["X"][ids],
            train_y=y[ids],
            train_prior=v["self24"][ids],
            test_X=q["X"],
            test_prior=q["self24"],
        )
    np.savez_compressed(root / f"rules_{clock}.npz", **pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["select", "fit"])
    p.add_argument("--clock", type=int, default=48)
    o = p.parse_args()
    if o.stage == "select":
        select(o.root)
    else:
        fit(o.root, o.clock)
