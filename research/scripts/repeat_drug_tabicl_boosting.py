"""Fit three public boosted-tree packages with donor-disjoint calibration, then rescore both comparisons."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_dose import unit_weights
from repeat_drug_tabicl_data import PANELS
from repeat_drug_tabicl_score import NOMINATED, assess
from repeat_drug_tabicl_transfer import NOMINEE, hierarchy, response_bins, shifted


def fit_one(engine, objective, x, y, fam, valid, q):
    from catboost import CatBoostRegressor, Pool
    from lightgbm import LGBMRegressor, early_stopping
    from xgboost import XGBRegressor

    hist = ~valid
    wt = unit_weights(fam[valid]) * valid.sum()
    shared = {"learning_rate": 0.045, "max_depth": 6, "random_state": 98162}
    max_trees = 400
    if engine == "catboost":
        settings = dict(
            **shared,
            loss_function="MAE" if objective == "mae" else "RMSE",
            eval_metric="MAE",
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
        reg = CatBoostRegressor(iterations=max_trees, **settings).fit(
            x[hist],
            y[hist],
            eval_set=Pool(x[valid], y[valid], weight=wt),
            early_stopping_rounds=30,
        )
        trees = reg.get_best_iteration() + 1
        best = CatBoostRegressor(iterations=trees, **settings)
    elif engine == "xgboost":
        settings = dict(
            **shared,
            objective="reg:absoluteerror" if objective == "mae" else "reg:squarederror",
            eval_metric="mae",
            n_jobs=1,
            tree_method="hist",
        )
        reg = XGBRegressor(
            n_estimators=max_trees, early_stopping_rounds=30, **settings
        ).fit(
            x[hist],
            y[hist],
            eval_set=[(x[valid], y[valid])],
            sample_weight_eval_set=[wt],
            verbose=False,
        )
        trees = reg.best_iteration + 1
        best = XGBRegressor(n_estimators=trees, **settings)
    else:
        settings = dict(
            **shared,
            objective="regression_l1" if objective == "mae" else "regression_l2",
            metric="mae",
            verbosity=-1,
            n_jobs=1,
            num_leaves=31,
            force_col_wise=True,
        )
        reg = LGBMRegressor(n_estimators=max_trees, **settings).fit(
            x[hist],
            y[hist],
            eval_set=[(x[valid], y[valid])],
            eval_sample_weight=[wt],
            callbacks=[early_stopping(30, first_metric_only=True, verbose=False)],
        )
        trees = reg.best_iteration_
        best = LGBMRegressor(n_estimators=trees, **settings)
    if not 1 <= trees <= max_trees:
        raise ValueError("Undefined validation-selected tree count")
    return best.fit(x, y).predict(q), trees


def forecast(root, panel):
    out = root / "tabicl"
    stage = out / panel
    dest = out / "boosting"
    estimates = {}
    iters = {}
    with (
        np.load(stage / "inputs.npz") as z,
        np.load(stage / "conventional_inputs.npz") as original,
    ):
        fam = original["family"][original["training"]]
        valid = np.array(
            [
                int.from_bytes(
                    hashlib.sha256(("drug-boost-v1/" + f).encode()).digest()[:8], "big"
                )
                % 5
                == 0
                for f in fam
            ]
        )
        x = z["train_X"]
        q = z["test_X"]
        native = z["train_y"]
        if set(fam[valid]) & set(fam[~valid]) or len(fam) != len(x):
            raise ValueError("Internal donor split invalid")
        for engine in ("xgboost", "lightgbm", "catboost"):
            for prior in ("direct", "linear", "hill"):
                for obj in ("mae", "mse"):
                    name = f"{engine}_{prior}_{obj}"
                    base = 0 if prior == "direct" else z["train_" + prior]
                    target = 0 if prior == "direct" else z["test_" + prior]
                    v, iters[name] = fit_one(
                        engine, obj, x, native - base, fam, valid, q
                    )
                    estimates[name] = v + target
    estimates["three_engine_residual_mean"] = np.mean(
        [v for k, v in estimates.items() if k.endswith(("linear_mae", "hill_mae"))],
        axis=0,
    )
    v = np.stack(list(estimates.values()))
    if v.shape != (19, len(q)) or not np.isfinite(v).all():
        raise ValueError("Incomplete boosting bank")
    np.savez_compressed(dest / (panel + ".npz"), names=list(estimates), values=v)
    write_json(
        dest / (panel + ".json"),
        {
            "selected_trees": iters,
            "validation_families": len(set(fam[valid])),
            "packages": {
                k: importlib.metadata.version(k)
                for k in ("catboost", "lightgbm", "xgboost")
            },
            "inputs_sha256": digest(stage / "inputs.npz"),
        },
    )
    print(panel, v.shape, flush=True)


def seal(root):
    dest = root / "tabicl/boosting"
    sums = {"frozen_plan.md": digest(dest / "frozen_plan.md")}
    for p in PANELS:
        for suffix in (".npz", ".json"):
            k = p + suffix
            sums[k] = digest(dest / k)
    write_json(dest / "seal.json", sums)


def calibrate(root):
    out = root / "tabicl"
    dest = out / "boosting"
    reserve = set()
    pieces = []
    for p in PANELS:
        with np.load(out / p / "queries.npz") as z:
            reserve.update(z["family"][~z["historical"]])
    for p in PANELS:
        with (
            np.load(out / p / "queries.npz") as q,
            np.load(root / p / "held.npz") as h,
            np.load(root / p / "forecasts.npz") as old,
            np.load(out / p / "controls.npz") as new,
            np.load(dest / (p + ".npz")) as trees,
            np.load(out / p / "inputs.npz") as masked,
        ):
            hist = q["historical"]
            kept = ~hist | ~np.isin(q["family"], list(reserve))
            truth = np.full(len(hist), np.nan)
            truth[hist] = h["actual"]
            for k, field in [
                ("site", "sites"),
                ("family", "families"),
                ("drug", "drugs"),
            ]:
                if not (
                    np.array_equal(q[k][hist], h[field])
                    and np.array_equal(q[k][hist], old[field])
                    and np.array_equal(q[k][~hist], new[field])
                ):
                    raise ValueError("Historical to new row alignment changed")
            matrix = np.r_[np.c_[old["values"], new["values"]], trees["values"]].T
            tree_names = trees["names"].tolist()
            pieces.append(
                [
                    v[kept]
                    for v in [
                        matrix,
                        q["site"],
                        q["family"],
                        q["drug"],
                        masked["test_X"][:, 5:9],
                        truth,
                        hist,
                    ]
                ]
            )
    x, site, fam, drug, neighbors, y, hist = [
        np.concatenate(col) for col in zip(*pieces)
    ]
    if set(fam[hist]) & set(fam[~hist]):
        raise ValueError("Calibration donor overlap")
    bins = response_bins(neighbors, site, hist)
    models = {}
    for name, cols in [("trees19", slice(48, None)), ("conventional67", slice(None))]:
        models.update(
            {
                name + "_" + k: v
                for k, v in hierarchy(
                    np.ascontiguousarray(x[:, cols]), y, site, drug, fam, bins, hist
                ).items()
            }
        )
    bias = shifted(x[:, 48:], y, site, drug, fam, hist)
    models.update({"bias_" + name: bias[:, i] for i, name in enumerate(tree_names)})
    vals = np.stack(list(models.values()))
    if len(models) != 37 or not np.isfinite(vals).all():
        raise ValueError("Missing equally calibrated tree challengers")
    np.savez_compressed(
        dest / "calibrated.npz",
        names=list(models),
        values=vals,
        site=site[~hist],
        family=fam[~hist],
        drug=drug[~hist],
    )
    write_json(
        dest / "calibration_seal.json",
        {
            k: digest(dest / k)
            for k in ["calibrated.npz", "calibration_plan.md", "seal.json"]
        },
    )


def score(root):
    out = root / "tabicl"
    dest = out / "boosting"
    record = json.loads((dest / "seal.json").read_text())
    if any(digest(dest / k) != h for k, h in record.items()):
        raise ValueError("Boosting forecasts changed")
    pieces = {}
    for panel in PANELS:
        with (
            np.load(out / panel / "combined.npz") as native,
            np.load(out / panel / "scored_truth.npz") as truth,
            np.load(dest / (panel + ".npz")) as trees,
        ):
            for s in np.unique(native["site"]):
                take = (native["site"] == s) & ~native["historical"]
                pieces.setdefault(s, []).append(
                    (
                        native["values"][:, take],
                        trees["values"][:, take],
                        truth["actual"][take],
                        native["family"][take],
                        native["drug"][take],
                        native["strictly_new"][take],
                    )
                )
            original = native["names"].tolist()
            added = trees["names"].tolist()
    summary = {}
    with (
        np.load(out / "transfer/forecasts.npz") as secondary,
        np.load(dest / "calibrated.npz") as meta_trees,
    ):
        for s, parts in pieces.items():
            base, trees = [
                np.concatenate([p[i] for p in parts], axis=1) for i in [0, 1]
            ]
            y, f, d, strict = [
                np.concatenate([p[i] for p in parts]) for i in range(2, 6)
            ]
            k = secondary["site"] == s
            if not np.array_equal(f, secondary["family"][k]) or not np.array_equal(
                d, secondary["drug"][k]
            ):
                raise ValueError("Transfer query order differs")
            for method, names, vals, nominee, comparison in [
                ("primary", original, base, NOMINATED, original[:48]),
                (
                    "transfer",
                    secondary["names"].tolist(),
                    secondary["values"][:, k],
                    NOMINEE,
                    original,
                ),
            ]:
                joined_names = [*names, *added]
                joined_values = np.r_[vals, trees]
                if method == "transfer":
                    if not np.array_equal(
                        meta_trees["family"][k], f
                    ) or not np.array_equal(meta_trees["drug"][k], d):
                        raise ValueError("Extended calibrated rows differ")
                    joined_names.extend(meta_trees["names"].tolist())
                    joined_values = np.r_[joined_values, meta_trees["values"][:, k]]
                for test, mask in [("new", np.ones(len(y), bool)), ("strict", strict)]:
                    summary.setdefault(s, {}).setdefault(method, {})[test] = assess(
                        joined_names,
                        joined_values[:, mask],
                        y[mask],
                        f[mask],
                        d[mask],
                        candidate=nominee,
                        original_names=comparison,
                    )
    write_json(dest / "scores.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "seal", "calibrate", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("--panel", choices=PANELS)
    a = p.parse_args()
    if a.stage == "fit":
        forecast(a.root, a.panel)
    else:
        {"seal": seal, "calibrate": calibrate, "score": score}[a.stage](a.root)
