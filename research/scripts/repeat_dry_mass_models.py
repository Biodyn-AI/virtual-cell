"""Fit equal-input dry-mass forecasts and out-of-acquisition components for the prospective mixture."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_design import balanced_reference
from repeat_dry_mass_forecast import physical_weights
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def acquisition_folds(frame):
    folds = np.full(len(frame), -1)
    for study, idx in frame.groupby("study", sort=True).indices.items():
        local = frame.iloc[idx]
        acquisitions = sorted(
            set(local.acquisition),
            key=lambda a: hashlib.sha256((study + "/" + a).encode()).hexdigest(),
        )
        # Offset each study's round-robin assignment so that a single-study panel cannot fill an entire fold.
        offset = int.from_bytes(hashlib.sha256(study.encode()).digest()[:2], "big") % 3
        mapping = {a: (i + offset) % 3 for i, a in enumerate(acquisitions)}
        folds[idx] = [mapping[a] for a in local.acquisition]
    return folds


def study_weights(frame):
    w = np.zeros(len(frame))
    sites = frame.groupby("study", sort=True).indices
    for idx in sites.values():
        w[idx] = physical_weights(frame.iloc[idx]) / len(sites)
    return w


def ridge_transfer(x, y, q, base, finish, weights, alpha=16.0):
    sc = StandardScaler().fit(x, sample_weight=weights)
    model = Ridge(alpha=alpha).fit(
        sc.transform(x), y - base, sample_weight=weights * len(weights)
    )
    return model.predict(sc.transform(q)) + finish


def numerical(x, y, q, base, finish, weights):
    output = {}
    sc = StandardScaler().fit(x, sample_weight=weights)
    a, b = sc.transform(x), sc.transform(q)
    for style in ("direct", "residual"):
        ref = base if style == "residual" else 0
        target = finish if style == "residual" else 0
        fit_y = y - ref
        for strength in (0.1, 1.0, 16.0, 100.0, 1000.0):
            r = Ridge(strength).fit(a, fit_y, sample_weight=weights * len(y))
            output[f"ridge/{strength}/{style}"] = r.predict(b) + target
        if style == "residual":
            output["calibration/median_shift"] = np.median(fit_y) + target
        else:
            output["calibration/median"] = np.full(len(q), np.median(fit_y))
        for name, est in (
            (
                "extra",
                ExtraTreesRegressor(
                    n_estimators=180, min_samples_leaf=6, random_state=426, n_jobs=1
                ),
            ),
            (
                "forest",
                RandomForestRegressor(
                    n_estimators=120, min_samples_leaf=8, random_state=426, n_jobs=1
                ),
            ),
            (
                "hist_abs",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=130,
                    min_samples_leaf=18,
                    random_state=426,
                ),
            ),
            (
                "hist_sq",
                HistGradientBoostingRegressor(
                    max_iter=130, min_samples_leaf=18, random_state=426
                ),
            ),
            ("huber", HuberRegressor(max_iter=1200)),
        ):
            est.fit(a, fit_y, sample_weight=weights * len(y))
            output[f"{name}/{style}"] = est.predict(b) + target
        for k in (3, 10, 35, 100):
            est = KNeighborsRegressor(
                n_neighbors=min(k, len(y)), weights="distance"
            ).fit(a, fit_y)
            output[f"neighbors/{k}/{style}"] = est.predict(b) + target
    return output


def booster(x, y, q, base, finish, w):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    outputs = {}
    for task in ("direct", "residual"):
        target = y if task == "direct" else y - base
        offset = 0 if task == "direct" else finish
        for name, model in (
            (
                "xgboost",
                XGBRegressor(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.04,
                    n_jobs=1,
                    random_state=426,
                ),
            ),
            (
                "catboost",
                CatBoostRegressor(
                    iterations=220,
                    depth=5,
                    learning_rate=0.04,
                    loss_function="MAE",
                    thread_count=1,
                    verbose=False,
                    allow_writing_files=False,
                    random_seed=426,
                ),
            ),
            (
                "lightgbm",
                LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=180,
                    num_leaves=19,
                    learning_rate=0.04,
                    n_jobs=1,
                    verbosity=-1,
                    random_state=426,
                ),
            ),
        ):
            model.fit(x, target, sample_weight=w * len(w))
            outputs[f"{name}/{task}"] = model.predict(q) + offset
    return outputs


def fit(root, task, weights):
    frame = pd.read_csv(
        root / "model_rows.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    with np.load(root / "features.npz") as z:
        ids = z["ids"]
        if (
            not np.array_equal(ids, frame.track_id)
            or np.any(z["train"] & z["test"])
            or np.isfinite(z["y"][z["test"]]).any()
        ):
            raise ValueError("Invalid training and query roles")
        train = np.flatnonzero(z["train"])
        query = np.flatnonzero(z["test"])
        shapes, full, y = z["shape"], z["full"], z["y"]
        names = z["names"].tolist()
        native = z["native"]
    anchor = native[:, names.index("mass_rate/local_prior")]
    out = {}
    oof = {}
    directory = root / "parts"
    directory.mkdir(exist_ok=True)
    family = task in ("tabicl", "tabdpt", "kumo_small", "kumo_medium", "kumo_large")
    if family:
        from repeat_turnover_sparse_predict import public

    def issue(tr, qu, feature, tag, complete):
        # The public-model budget is identical across architectures, fixed by physical date and cell hash.
        chosen = balanced_reference(frame, tr, 1536) if family else tr
        x = feature[chosen]
        q = feature[qu]
        target = y[chosen]
        base = anchor[chosen]
        finish = anchor[qu]
        w = study_weights(frame.iloc[chosen])
        if task == "classical":
            if complete:
                p = numerical(x, target, q, base, finish, w)
            else:
                p = {
                    "ridge/16.0/residual": ridge_transfer(x, target, q, base, finish, w)
                }
        elif task == "boosted":
            p = booster(x, target, q, base, finish, w)
        else:
            p = {}
            for mode in ("direct", "residual"):
                training = target if mode == "direct" else target - base
                offset = 0 if mode == "direct" else finish
                o = public(x, training, q, task, weights)
                p.update({mode + "/" + k: v + offset for k, v in o.items()})
        return {tag + "/" + k: v for k, v in p.items()}

    for key, features in (("full", full), ("shape", shapes)):
        field = issue(train, query, features, key, True)
        out.update(field)
        if key == "full":
            if task in ("classical", "tabicl"):
                folds = acquisition_folds(frame.iloc[train].reset_index(drop=True))
                for fold in sorted(set(folds)):
                    sub = train[folds != fold]
                    held = train[folds == fold]
                    oo = issue(sub, held, features, key, False)
                    for n, v in oo.items():
                        oof.setdefault(n, np.full(len(train), np.nan))[
                            folds == fold
                        ] = v
                if any(not np.isfinite(v).all() for v in oof.values()):
                    raise ValueError("Unissued independent training forecast")
            if task in ("classical", "tabicl"):
                # Repeat with no historical processed Harvard data, and with no labels from the receiving laboratory.
                part = issue(
                    train[frame.study.iloc[train].to_numpy() != "Harvard"],
                    query,
                    features,
                    "no_harvard",
                    False,
                )
                out.update(part)
                for receiver in sorted(frame.study.iloc[query].unique()):
                    mask = frame.study.iloc[query].to_numpy() == receiver
                    excluded = frame.study.iloc[train].to_numpy() != receiver
                    part = issue(
                        train[excluded],
                        query[mask],
                        features,
                        "no_receiving_labels",
                        False,
                    )
                    for n, v in part.items():
                        out.setdefault(n, np.full(len(query), np.nan))[mask] = v
    if task == "classical":
        out.update({"native/" + k: native[query, i] for i, k in enumerate(names)})
    methods = sorted(out)
    oof_names = sorted(oof)
    values = np.column_stack([out[k] for k in methods])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete dry-mass forecast")
    np.savez_compressed(
        directory / (task + ".npz"),
        ids=ids[query],
        names=np.array(methods),
        values=values,
        train_ids=ids[train],
        oof_names=np.array(oof_names, dtype=str),
        oof=np.column_stack([oof[k] for k in oof_names])
        if oof
        else np.empty((len(train), 0)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "task",
        choices=[
            "classical",
            "boosted",
            "tabicl",
            "tabdpt",
            "kumo_small",
            "kumo_medium",
            "kumo_large",
        ],
    )
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    fit(a.root, a.task, a.weights)
