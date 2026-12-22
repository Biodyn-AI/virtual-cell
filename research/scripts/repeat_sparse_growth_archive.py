"""Issue registered nuclear growth forecasts using strictly historical acquisition outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_sparse_growth import features, history, mechanism, model_bank, weights
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

CANDIDATES = (
    "kinetics_and_direct_ridge",
    "kinetic_ridge_and_huber",
    "native_and_tabicl",
    "analog_and_residual_tabicl",
    "mixed_native_analog",
    "mixed_with_tabdpt",
)
FOLDS = ("Vanderbilt", "Boston region", "Düsseldorf")


def institution(sites):
    return np.where(
        sites.str.startswith("HTS"),
        "Vanderbilt",
        np.where(
            sites == "Düsseldorf",
            "Düsseldorf",
            np.where(
                sites.str.startswith("Boston") | (sites == "Harvard"),
                "Boston region",
                sites,
            ),
        ),
    )


def compound_key(names):
    """Match deposited drug display names without changing the source dose-group keys."""
    return (
        names.str.strip()
        .str.casefold()
        .replace({"bez235": "dactolisib", "nvp-bez235": "dactolisib"})
        .to_numpy()
    )


def analog(frame, X, train, query):
    """Transport a historical growth-rate change to a similar cell/dose; equalize source studies."""
    # A study-wide location offset carries little information about the next rate of an unknown assay.
    out = np.full((int(query.sum()), 5), np.nan)
    src = frame.loc[train]
    dst = frame.loc[query]
    if not len(src):
        raise ValueError("No previous counts to transfer")
    source_x, query_x = X[train], X[query]
    src_y = np.log2((src.count72.to_numpy() + 1) / (src.count48.to_numpy() + 1))
    a24, a48 = src.count24.to_numpy() + 1, src.count48.to_numpy() + 1
    old = np.log2(a48 / a24)
    query_rate = np.log2((dst.count48.to_numpy() + 1) / (dst.count24.to_numpy() + 1))

    def retrieve(sx, qx, y, rate):
        val = NearestNeighbors(
            n_neighbors=min(24, len(sx)), algorithm="brute", n_jobs=1
        ).fit(sx)
        d, j = val.kneighbors(qx)
        # Downweight distant training conditions and give the closest records the strongest influence.
        scale = np.maximum(np.median(d, axis=1, keepdims=True), 0.15)
        w = np.exp(-(np.minimum(d / scale, 30) ** 2))
        w /= w.sum(1, keepdims=True)
        return (w * y[j]).sum(1), (w * (y - rate)[j]).sum(1), d[:, 0]

    general = []
    for site in src.site.unique():
        sel = (src.site == site).to_numpy()
        general.append(retrieve(source_x[sel], query_x, src_y[sel], old[sel]))
    direct, delta, dist = np.asarray(general).transpose(1, 0, 2)
    soft = 1 / (0.4 + dist) ** 2
    soft /= soft.sum(0, keepdims=True)
    by_source = (soft * direct).sum(0)
    out[:, 0] = by_source
    out[:, 1] = query_rate + (soft * delta).sum(0)
    out[:, 2] = out[:, 1]
    out[:, 3] = 0
    out[:, 4] = dist.min(0)
    source_drug, query_drug = compound_key(src.drug), compound_key(dst.drug)
    for drug in np.intersect1d(source_drug, query_drug):
        match = source_drug == drug
        q = query_drug == drug
        _, diff, _ = retrieve(source_x[match], query_x[q], src_y[match], old[match])
        out[q, 2] = query_rate[q] + diff
        out[q, 3] = 1
    return out


def nominate(scores, candidates=CANDIDATES):
    ratios = {}
    for name in candidates:
        ratios[name] = {
            block: float(
                np.mean(
                    [m[name] / max(m["previous_rate"], 1e-8) for m in labs.values()]
                )
            )
            for block, labs in scores.items()
        }
    return min(candidates, key=lambda k: (max(ratios[k].values()), k)), ratios


def prepare(root, hold):
    trainframe = pd.read_csv(root / "development.csv.gz")
    keys = sorted(set(institution(trainframe.site)))
    if hold == "external":
        receiving = pd.read_csv(root / "receiving.csv.gz")
        if "count72" in receiving and np.isfinite(receiving.count72).any():
            raise ValueError("Held 72-hour data in input")
        frame = pd.concat([trainframe, receiving], ignore_index=True)
    else:
        if hold not in keys:
            raise ValueError(hold)
        frame = trainframe
    origin = institution(frame.site)
    good = (frame.dose.to_numpy() > 0) & (frame.scored.fillna(0).to_numpy() > 0)
    query = (
        np.arange(len(frame)) >= len(trainframe)
        if hold == "external"
        else origin == hold
    )
    train = good & ~query
    z = features(frame)
    # Archive distances depend on observable growth, same-panel untreated growth, dose order, neighbor rate and relative density.
    obs = z["X"][:, [0, 1, 3, 4, 7]] / np.array([0.6, 0.6, 0.5, 0.6, 0.35])
    q_analog = analog(frame, obs, train, query)
    a = np.full((len(frame), 5), np.nan)
    a[query] = q_analog
    for site in sorted(set(origin[train])):
        m = train & (origin == site)
        a[m] = analog(frame, obs, train & ~m, m)
    native, setting = model_bank(z, frame, train, query)
    factor = float(setting.split("/")[0].split("_")[1])
    tau = float(setting.split("/")[1].split("_")[1])
    phy = mechanism(z, factor, tau)
    # Compare identical techniques before and after the physically motivated capacity/delay offsets.
    X = np.column_stack(
        [z["X"], a, np.log2(z["b"]), np.log1p(frame.replicates.to_numpy()), phy]
    )
    y = np.log2((frame.count72.to_numpy() + 1) / (frame.count48.to_numpy() + 1))
    ids = np.array(
        [
            json.dumps(
                [str(v) for v in group[:4]] + [float(group[4])],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for group in frame[["site", "plate", "line", "drug", "dose"]].itertuples(
                index=False, name=None
            )
        ]
    )
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated dose group")
    dest = root / "features"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"{hold}.npz",
        train=X[train],
        target=y[train],
        weights=weights(frame[train]),
        query=X[query],
        ids=ids[query],
        y_query=np.full(query.sum(), np.nan) if hold == "external" else y[query],
        native_train=phy[train],
        native_query=phy[query],
        analog=q_analog,
        train_site=frame.site.to_numpy(dtype=str)[train],
        site=frame.site.to_numpy(dtype=str)[query],
        drug=frame.drug.to_numpy(dtype=str)[query],
        plate=frame.plate.to_numpy(dtype=str)[query],
        line=frame.line.to_numpy(dtype=str)[query],
        dose=frame.dose.to_numpy()[query],
        count24=frame.count24.to_numpy()[query],
        count48=frame.count48.to_numpy()[query],
    )
    native.update(
        {
            "archive_direct": q_analog[:, 0],
            "archive_residual": q_analog[:, 1],
            "same_drug_archive": q_analog[:, 2],
            "archive_hybrid": (q_analog[:, 1] + q_analog[:, 2]) / 2,
        }
    )
    save(root, hold, "native", ids[query], native)


def save(root, fold, stage, ids, models):
    vals = np.stack(list(models.values()), axis=1)
    if vals.shape != (len(ids), len(models)) or not np.isfinite(vals).all():
        raise ValueError("Incomplete growth prediction")
    directory = root / "parts"
    directory.mkdir(exist_ok=True)
    path = directory / f"{fold}_{stage}.npz"
    if path.exists():
        with np.load(path) as old:
            if (
                old["names"].tolist() != list(models)
                or not np.array_equal(old["ids"], ids)
                or not np.allclose(old["values"], vals, atol=1e-10, rtol=0)
            ):
                raise ValueError(f"Different stored forecasts: {path.name}")
        return
    scratch = path.with_suffix(".partial.npz")
    np.savez_compressed(scratch, ids=ids, names=np.array(list(models)), values=vals)
    scratch.rename(path)


def balanced_training(sites, cap):
    rng = np.random.default_rng(42)
    by = [rng.permutation(np.flatnonzero(sites == s)) for s in np.unique(sites)]
    return np.array(
        [group[i] for i in range(max(map(len, by))) for group in by if i < len(group)][
            :cap
        ]
    )


def issue(root, fold, stage, weight):
    with np.load(root / "features" / f"{fold}.npz") as z:
        X, y, Q, w = z["train"], z["target"], z["query"], z["weights"]
        base, offset = z["native_train"], z["native_query"]
        ids = z["ids"]
        if stage == "numeric":
            models = {}
            for name, est in [
                (
                    "extra",
                    ExtraTreesRegressor(
                        n_estimators=240, min_samples_leaf=4, n_jobs=2, random_state=42
                    ),
                ),
                (
                    "hist",
                    HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=180,
                        min_samples_leaf=15,
                        random_state=42,
                    ),
                ),
                ("ridge", Ridge(alpha=35.0)),
            ]:
                for tag, prior, end in (("direct", 0, 0), ("residual", base, offset)):
                    scaler = StandardScaler().fit(X, sample_weight=w)
                    est.fit(scaler.transform(X), y - prior, sample_weight=w)
                    models[f"archive_{name}/{tag}"] = (
                        est.predict(scaler.transform(Q)) + end
                    )
        elif stage in ("tabicl", "tabicl_all", "tabdpt"):
            # The protein helper clips forecasts to [0,1], which is wrong for log growth.
            # Use official quantile model functions directly on the native count-change scale.
            models = {}
            for tag, prior, end in (("direct", 0, 0), ("residual", base, offset)):
                if stage in ("tabicl", "tabicl_all"):
                    from repeat_tabicl_regression import tabicl_predict

                    pick = (
                        balanced_training(z["train_site"], 1536)
                        if stage == "tabicl"
                        else np.arange(len(X))
                    )
                    raw = tabicl_predict(
                        X[pick],
                        (y - prior)[pick],
                        Q,
                        weight,
                        "cpu",
                        8,
                        query_batch_size=192,
                    )
                else:
                    import torch
                    from tabdpt import (
                        TabDPTRegressor,
                        distribution_mean,
                        distribution_median,
                    )

                    torch.set_num_threads(2)
                    est = TabDPTRegressor(
                        model_weight_path=str(weight),
                        device="cpu",
                        use_flash=False,
                        compile=False,
                        verbose=False,
                    )
                    est.fit(X, y - prior)
                    out = est.predict(
                        Q,
                        n_ensembles=8,
                        context_size=min(1536, len(X)),
                        batch_size=384,
                        seed=42,
                        output_type="full",
                    )
                    raw = {
                        "median": distribution_median(out),
                        "mean": distribution_mean(out),
                    }
                for k, v in raw.items():
                    models[f"{stage}/{tag}/{k}"] = v + end
        elif stage == "boosted":
            from catboost import CatBoostRegressor
            from lightgbm import LGBMRegressor
            from xgboost import XGBRegressor

            models = {}
            engines = {
                "cat": CatBoostRegressor(
                    iterations=450,
                    depth=6,
                    loss_function="MAE",
                    thread_count=2,
                    verbose=False,
                    allow_writing_files=False,
                    random_seed=42,
                ),
                "lightgbm": LGBMRegressor(
                    n_estimators=400,
                    learning_rate=0.04,
                    num_leaves=20,
                    objective="regression_l1",
                    n_jobs=2,
                    verbosity=-1,
                    random_state=42,
                ),
                "xgboost": XGBRegressor(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.04,
                    n_jobs=2,
                    random_state=42,
                ),
            }
            for name, est in engines.items():
                for tag, prior, end in (("direct", 0, 0), ("residual", base, offset)):
                    models[f"{name}/{tag}"] = (
                        est.fit(X, y - prior, sample_weight=w).predict(Q) + end
                    )
        else:
            import torch
            from repeat_kumo_regression import kumo_predict

            torch.set_num_threads(2)
            models = {
                stage + "/" + k: v
                for k, v in kumo_predict(
                    X, y, Q, weight, size=stage.split("_")[1]
                ).items()
            }
        save(root, fold, stage, ids, models)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fold")
    p.add_argument("stage")
    p.add_argument("--weights", type=Path)
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    if a.stage == "history":
        history(a.history).to_csv(
            a.root / "development.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    elif a.stage == "prepare":
        prepare(a.root, a.fold)
    else:
        issue(a.root, a.fold, a.stage, a.weights)
