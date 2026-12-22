"""Finite-volume glycolytic changes and equal-information red-cell storage controls."""

import itertools
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHEM = ("glucose", "lactate")
PARTITION = {"extracellular": (0.0, 0.0), "equal": (1.0, 1.0), "water": (0.76, 0.60)}
PARAMS = list(
    itertools.product(
        (0.0, 2.0, 10.0),
        (5.0, 20.0, 80.0, np.inf),
        (1.6, 2.0),
        PARTITION,
        (0.0, 0.5, 1.0),
    )
)
DAMP = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def observed_rate(row):
    """Signed extracellular concentration changes in mmol per liter per day."""
    return np.array([row[k + "2"] - row[k + "1"] for k in CHEM]) / (
        row["day2"] - row["day1"]
    )


def compartment(row, km, ki, yield_lactate, partition, mix, uncoupled=False):
    """Integrate donor-specific glycolytic flux in fixed initial distribution volumes."""
    g, l = row["glucose2"], row["lactate2"]
    h = row["hct2"]
    # Normalize total bag volume to one. All projected outputs are extracellular mM.
    vg, vl = (1 - h + h * c for c in partition)
    dg, dl = observed_rate(row)
    qg = max(0.0, -dg * vg)
    ql = max(0.0, dl * vl / yield_lactate)

    def activation(s, p):
        sat = 1.0 if km == 0.0 else s / (km + s)
        return sat / (1 + p / ki)

    prefix_mean = 0.5 * (
        activation(row["glucose1"], row["lactate1"]) + activation(g, l)
    )
    if prefix_mean <= 0:
        return np.array([g, l])
    common = mix * qg + (1 - mix) * ql
    rate_g, rate_l = (qg, ql) if uncoupled else (common, common)
    horizon = row["requested_day"] - row["day2"]
    nsteps = max(1, int(np.ceil(horizon / 0.25)))
    dt = horizon / nsteps
    for _ in range(nsteps):
        effective = activation(g, l) * dt / prefix_mean
        consumed = min(g * vg, rate_g * effective)
        # With one flux, carbon can enter lactate only while extracellular substrate remains.
        produced = rate_l * effective if uncoupled else consumed
        g = max(0.0, g - consumed / vg)
        l += yield_lactate * produced / vl
    return np.array([g, l])


def windows(concentrations):
    """Consecutive triples preserve physical source grouping and actual relative clocks."""
    rows = []
    for (site, arm), group in concentrations.groupby(["site", "arm"], sort=True):
        group = group.sort_values("day").reset_index(drop=True)
        for i in range(len(group) - 2):
            subset = group.iloc[i : i + 3]
            days = subset["day"].to_numpy(float)
            if np.any(np.diff(days) < 4) or np.any(np.diff(days) > 21):
                continue
            row = {
                "site": site,
                "arm": arm,
                "id": f"{site}/{arm}/{int(days[0])}",
                "day1": 0.0,
                "day2": days[1] - days[0],
                "requested_day": days[2] - days[0],
                "hct1": 0.6,
                "hct2": 0.6,
            }
            for k in CHEM:
                row.update({f"{k}{j}": v for j, v in enumerate(subset[k], 1)})
            rows.append(row)
    return pd.DataFrame(rows)


def score_weights(frame):
    # Equal weight for each center, then each additive arm within that center.
    n_arms = frame.groupby("site")["arm"].transform("nunique")
    n_rows = frame.groupby(["site", "arm"])["id"].transform("size")
    w = 1 / (n_arms * n_rows)
    return (w / w.sum()).to_numpy()


def structured_key(param):
    km, ki, y, part, mix = param
    return f"kinetic/Km{km:g}/Ki{ki:g}/yield{y:g}/{part}/glucose_weight{mix:g}"


def physical_bank(frame):
    rows = frame.to_dict("records")
    return {
        structured_key(p): np.stack(
            [compartment(r, p[0], p[1], p[2], PARTITION[p[3]], p[4]) for r in rows]
        )
        for p in PARAMS
    }


def concentrations(frame, number):
    return frame[[k + str(number) for k in CHEM]].to_numpy(float)


def slopes(frame):
    return (concentrations(frame, 2) - concentrations(frame, 1)) / (
        frame.day2 - frame.day1
    ).to_numpy()[:, None]


def features(frame):
    g = concentrations(frame, 2)
    s = slopes(frame)
    return np.column_stack(
        (
            concentrations(frame, 1),
            g,
            s,
            frame.day2 - frame.day1,
            frame.requested_day - frame.day2,
            frame.hct1,
            frame.hct2,
        )
    )


def attenuation_bank(frame):
    recent = concentrations(frame, 2)
    delta = slopes(frame) * (frame.requested_day - frame.day2).to_numpy()[:, None]
    return {
        f"damped/g{g:g}/l{l:g}": np.maximum(0.0, recent + delta * np.array([g, l]))
        for g, l in itertools.product(DAMP, DAMP)
    }


def empirical(train, forecast):
    start = concentrations(forecast, 2)
    horizon = (forecast.requested_day - forecast.day2).to_numpy()[:, None]
    test_s = slopes(forecast)
    histories = slopes(train)
    target_rate = (concentrations(train, 3) - concentrations(train, 2)) / (
        train.requested_day - train.day2
    ).to_numpy()[:, None]
    bank = {}
    w = score_weights(train)
    mean = (target_rate * w[:, None]).sum(axis=0)
    slope_prior = np.median(target_rate, axis=0)
    for k, t in [("mean", mean), ("median", slope_prior)]:
        for mix in (0.0, 0.25, 0.5, 0.75):
            bank[f"historical_rate/{k}/individual{mix:g}"] = np.maximum(
                0.0, start + horizon * (mix * test_s + (1 - mix) * t)
            )
    # Estimate the analyte-specific deterioration in the average measured earlier rate.
    denom = np.sum(w[:, None] * histories**2, axis=0)
    ratio = np.clip(
        np.sum(w[:, None] * histories * target_rate, axis=0) / np.maximum(denom, 1e-12),
        0.0,
        2.0,
    )
    bank["historical_scaled_recent_rate"] = np.maximum(
        0.0, start + horizon * test_s * ratio
    )
    x = features(train)
    q = features(forecast)
    estimators = {
        **{
            f"Ridge/{a}": make_pipeline(StandardScaler(), Ridge(alpha=a))
            for a in (0.1, 1.0, 10.0, 100.0)
        },
        **{
            f"kernel_ridge/{a}": make_pipeline(
                StandardScaler(), KernelRidge(alpha=a, kernel="rbf", gamma=0.1)
            )
            for a in (0.1, 1.0, 10.0)
        },
        **{
            f"nearest/{n}": make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(n_neighbors=min(n, len(train)), weights="distance"),
            )
            for n in (1, 3, 7)
        },
        **{
            f"ExtraTrees/{leaf}": ExtraTreesRegressor(
                n_estimators=96, min_samples_leaf=leaf, random_state=51, n_jobs=1
            )
            for leaf in (1, 3, 6)
        },
        **{
            f"RandomForest/{leaf}": RandomForestRegressor(
                n_estimators=96, min_samples_leaf=leaf, random_state=51, n_jobs=1
            )
            for leaf in (1, 3, 6)
        },
    }
    for name, est in estimators.items():
        for mode, y in [
            ("rate", target_rate),
            ("residual_rate", target_rate - histories),
            ("direct", concentrations(train, 3)),
        ]:
            pred = est.fit(x, y).predict(q)
            if mode == "rate":
                pred = start + horizon * pred
            elif mode == "residual_rate":
                pred = start + horizon * (test_s + pred)
            bank[f"{name}/{mode}"] = np.maximum(0.0, pred)
    return bank


def pick(names, bank, frame):
    y = concentrations(frame, 3)
    w = score_weights(frame)
    return min(
        names, key=lambda n: float(np.sum(w * np.mean(abs(y - bank[n]), axis=1)))
    )


def base_control(frame, kinetic, table, weights):
    p = next(params for params in PARAMS if structured_key(params) == kinetic)
    baseline = {"kinetic_chosen": table[kinetic]}
    for label, part, independent in [
        ("without_coupling", PARTITION[p[3]], True),
        ("without_partition", (1.0, 1.0), False),
    ]:
        baseline[label] = np.stack(
            [
                compartment(r, p[0], p[1], p[2], part, p[4], independent)
                for r in frame.to_dict("records")
            ]
        )
    for name, v in list(baseline.items()):
        baseline[name + "_blended"] = (
            weights * v + (1.0 - weights) * table["empirical_chosen"]
        )
    return baseline


def fit(train, receivers):
    """Choose the flux and the empirical components using only source-center holdouts."""
    pure = physical_bank(train)
    fixed = attenuation_bank(train)
    oof = defaultdict(list)
    indices = []
    for site, held in train.groupby("site", sort=True):
        rest = train[train.site != site]
        bank = empirical(rest, held)
        for n, p in bank.items():
            oof[n].extend(p)
        indices.extend(held.index)
    order = np.argsort(indices)
    oof = {k: np.asarray(v)[order] for k, v in oof.items()}
    pool = {**fixed, **oof}
    outer = defaultdict(list)
    idx = []
    for site, held in train.groupby("site", sort=True):
        rest = train[train.site != site]
        # Flexible estimators for selection use nested leave-center-out blocks.
        in_oof = defaultdict(list)
        inner_idx = []
        for inner, validation in rest.groupby("site", sort=True):
            for name, valuation in empirical(
                rest[rest.site != inner], validation
            ).items():
                in_oof[name].extend(valuation)
            inner_idx.extend(validation.index)
        inner_order = np.argsort(inner_idx)
        inner_pool = {k: np.asarray(v)[inner_order] for k, v in in_oof.items()}
        inner_pool.update({n: v[rest.index] for n, v in fixed.items()})
        e = pick(inner_pool, inner_pool, rest)
        phys = {n: v[rest.index] for n, v in pure.items()}
        k = pick(phys, phys, rest)
        outer["kinetic"].extend(pure[k][held.index])
        outer["empirical"].extend(pool[e][held.index])
        idx.extend(held.index)
    order = np.argsort(idx)
    cou = np.asarray(outer["kinetic"])[order]
    emp = np.asarray(outer["empirical"])[order]
    mixes = {f"{a:g}": a * cou + (1 - a) * emp for a in (0.0, 0.25, 0.5, 0.75, 1.0)}
    weight = float(pick(mixes, mixes, train))
    k = pick(pure, pure, train)
    e = pick(pool, pool, train)
    received = {
        **physical_bank(receivers),
        **attenuation_bank(receivers),
        **empirical(train, receivers),
    }
    received["empirical_chosen"] = received[e]
    received.update(base_control(receivers, k, received, weight))
    return received, {
        "kinetic": k,
        "empirical": e,
        "kinetic_weight": weight,
        "estimated_center_held_losses": {
            s: np.mean(
                abs(
                    concentrations(train, 3)[train.site == s]
                    - mixes[f"{weight:g}"][train.site == s]
                )
            ).item()
            for s in sorted(train.site.unique())
        },
    }
