"""Equal-input empirical, autoregressive and tabular ERK reporter benchmarks."""

import hashlib
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from repeat_erk_pulse_kinetics import observation_weights


def compact_context(frame, size):
    """Outcome-independent weighted sampling from all physical events."""
    if len(frame) <= size:
        return np.arange(len(frame))
    hashed = np.array(
        [
            int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")
            for s in frame.id
        ],
        dtype=np.uint64,
    )
    uniform = (hashed.astype(float) + 1) / (2.0**64 + 1)
    priority = -np.log(np.maximum(uniform, 1e-20)) / observation_weights(frame)
    order = np.argsort(priority, kind="stable")
    # Keep a reference from each laboratory when a context is large enough.
    first = frame.iloc[order].site.to_numpy()
    _, starts = np.unique(first, return_index=True)
    seeds = order[np.sort(starts)][:size]
    return np.sort(np.r_[seeds, order[~np.isin(order, seeds)][: size - len(seeds)]])


def calibrated_reference(train, query, keys):
    medians = (
        train.groupby(keys, sort=False)
        .response.median()
        .rename("_reference")
        .reset_index()
    )
    values = (
        query[keys]
        .merge(medians, on=keys, how="left", sort=False, validate="many_to_one")
        ._reference
    )
    pooled = query.site.map(train.groupby("site").response.median()).fillna(
        train.response.median()
    )
    return np.where(values.isna(), pooled.to_numpy(), values.to_numpy())


def empirical_controls(train, query):
    train, query = train.copy(), query.copy()
    for frame in (train, query):
        frame["period"] = [
            re.search(r"_period(\d+)$", v).group(1) if "_period" in v else "graded"
            for v in frame.field
        ]
    best_parent = calibrated_reference(train, query, ["acquisition", "dose_rank"])
    out = {
        "persistence/zero_change": np.zeros(len(query)),
        "historical/global_median": np.full(len(query), train.response.median()),
        "historical/acquisition_dose": best_parent,
        "historical/site_dose": calibrated_reference(
            train, query, ["site", "dose_rank"]
        ),
        "historical/field_dose": calibrated_reference(
            train, query, ["field", "dose_rank"]
        ),
        "historical/other_acquisition_same_schedule": calibrated_reference(
            train, query, ["site", "period", "pulse_index"]
        ),
        "autoregression/extrapolated_pretrend": np.log2(
            query.baseline / query.pre_2
        ).to_numpy()
        - 3.0 * query.pretrend.to_numpy(),
    }
    for col in ("last_response", "personal_median", "matched_dose_median"):
        previous = query[col].to_numpy()
        out["personal/" + col] = np.where(np.isfinite(previous), previous, best_parent)
    # A complete-history cell residual over a learned dose template is a direct
    # comparator for the mechanistic model's shrunken individual amplitude.
    train["_deviation"] = train.response.to_numpy() - calibrated_reference(
        train, train, ["acquisition", "dose_rank"]
    )
    ref = (
        train.groupby(["field", "track"])._deviation.agg(["sum", "count"]).reset_index()
    )
    individual = (
        query[["field", "track"]]
        .merge(ref, how="left", sort=False, validate="many_to_one")
        .fillna(0.0)
    )
    for shrink in (0, 1, 4, 12):
        denom = individual["count"].to_numpy() + shrink
        out[f"personal/dose_adjusted_shrink_{shrink}"] = best_parent + np.divide(
            individual["sum"].to_numpy(),
            denom,
            out=np.zeros(len(query)),
            where=denom > 0,
        )
    return out


NUMERIC = [
    "dose_rank",
    "relative_level",
    "logged_level",
    "pulse_index",
    "gap",
    "previous_level",
    "minute",
    "track",
    "baseline",
    "log_start",
    "pretrend",
    "precurve",
    "pre_6",
    "pre_4",
    "pre_2",
    "history_count",
    "matched_count",
    "last_response",
    "personal_median",
    "personal_mad",
    "matched_dose_median",
    "relative_start",
]


def matrices(train, query):
    cols = NUMERIC + [c for c in train if c.startswith("activation_")]
    x0, x1 = train[cols].to_numpy(float), query[cols].to_numpy(float)
    center = np.nanmedian(x0, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    missing0, missing1 = ~np.isfinite(x0), ~np.isfinite(x1)
    present = missing0.any(axis=0) | missing1.any(axis=0)
    x0 = np.c_[np.where(missing0, center, x0), missing0[:, present]]
    x1 = np.c_[np.where(missing1, center, x1), missing1[:, present]]
    for key in ("site", "acquisition", "field"):
        codes = {name: i for i, name in enumerate(sorted(set(train[key])))}
        x0 = np.c_[x0, train[key].map(codes).fillna(-1).to_numpy()]
        x1 = np.c_[x1, query[key].map(codes).fillna(-1).to_numpy()]
    return x0, x1


def classical_forecasts(train, query):
    if query.response.notna().any() or set(train.role) != {"calibration"}:
        raise ValueError("Only historical labels are permitted")
    train = train[train.response.notna()].reset_index(drop=True)
    out = empirical_controls(train, query)
    x, q = matrices(train, query)
    scale = StandardScaler().fit(x)
    x, q = scale.transform(x), scale.transform(q)
    y = train.response.to_numpy(float)
    weights = observation_weights(train) * len(train)
    for penalty in (1, 16, 128):
        out[f"full/ridge_{penalty}"] = (
            Ridge(penalty).fit(x, y, sample_weight=weights).predict(q)
        )
    for loss in ("squared_error", "absolute_error"):
        model = HistGradientBoostingRegressor(
            loss=loss,
            max_iter=125,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            random_state=41,
            early_stopping=False,
        )
        out["full/boosted_" + loss] = model.fit(x, y, sample_weight=weights).predict(q)
    trees = ExtraTreesRegressor(
        n_estimators=96, min_samples_leaf=12, n_jobs=1, random_state=41
    )
    out["full/extra_trees"] = trees.fit(x, y, sample_weight=weights).predict(q)
    near_cols = [
        NUMERIC.index(c)
        for c in (
            "dose_rank",
            "relative_level",
            "gap",
            "pretrend",
            "relative_start",
            "personal_median",
            "matched_dose_median",
        )
    ]
    _, neighbors = cKDTree(x[:, near_cols]).query(
        q[:, near_cols], k=min(32, len(train))
    )
    for number in (4, 16, 32):
        out[f"full/local_median_{number}"] = np.median(y[neighbors[:, :number]], axis=1)
    # A classic linear pulse-response system has repeated exponential memory
    # on the recorded schedule. The linear comparison uses all nine pulse kernels.
    kinetics = [i for i in range(len(NUMERIC), len(NUMERIC) + 9)]
    early = [
        NUMERIC.index(k)
        for k in (
            "pretrend",
            "relative_start",
            "dose_rank",
            "last_response",
            "matched_dose_median",
        )
    ]
    for tag, used in (("schedule", kinetics), ("ARX", kinetics + early)):
        out["impulse/" + tag] = (
            Ridge(16).fit(x[:, used], y, sample_weight=weights).predict(q[:, used])
        )
    ref = compact_context(train, 4096)
    compact = ExtraTreesRegressor(
        n_estimators=96, min_samples_leaf=8, n_jobs=1, random_state=41
    )
    out["balanced_4096/extra_trees"] = compact.fit(x[ref], y[ref]).predict(q)
    return out
