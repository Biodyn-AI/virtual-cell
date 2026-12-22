"""Fit calibrated, matched-input boosted alternatives using only earlier protein measurements."""

import argparse
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_landmark_predict import assay_inputs, balances, feature_sets
from repeat_turnover_landmark_source import F48, HOURS
from repeat_turnover_recovery_weights import gene_folds
from repeat_turnover_sparse_source import save_json, save_npz
from scipy.optimize import minimize

COMMON = ("direct/forest_96", "direct/ridge_32", "direct/boost", "null/median")
ADDED = tuple(
    mode + "/" + model
    for mode in ("direct", "residual")
    for model in ("catboost", "lightgbm", "xgboost")
)


def boosted_names():
    return sorted([*ADDED, "oof/best", "oof/convex", "equal/mean", "equal/median"])


def stack_weights(pred, actual):
    n = pred.shape[1]
    equal = np.full(n, 1 / n)

    def objective(w):
        return np.mean(abs(pred @ w - actual)) + 0.0005 * np.square(w - equal).sum()

    def gradient(w):
        return pred.T @ np.sign(pred @ w - actual) / len(pred) + 0.001 * (w - equal)

    fitted = minimize(
        objective,
        equal,
        jac=gradient,
        method="SLSQP",
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        bounds=[(0.0, 1.0)] * n,
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not fitted.success or np.min(fitted.x) < -1e-8 or abs(fitted.x.sum() - 1) > 1e-7:
        raise ValueError("Invalid origin-fold convex stack: " + fitted.message)
    w = np.clip(fitted.x, 0, 1)
    return w / w.sum()


def components(x, y, base, fit, query, originals):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    preds = {}
    if originals:
        common = {
            "direct/forest_96": ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=6,
                max_features=0.8,
                n_jobs=1,
                random_state=45,
            ),
            "direct/ridge_32": make_pipeline(StandardScaler(), Ridge(alpha=32)),
            "direct/boost": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=100,
                max_leaf_nodes=12,
                min_samples_leaf=14,
                l2_regularization=1,
                random_state=45,
            ),
        }
        for name, mdl in common.items():
            preds[name] = np.clip(mdl.fit(x[fit], y[fit]).predict(x[query]), -1, 1)
        preds["null/median"] = np.full(query.sum(), np.median(y[fit]))
    for mode, offset in (("direct", np.zeros(len(y))), ("residual", base)):
        algorithms = {
            "catboost": CatBoostRegressor(
                iterations=350,
                depth=5,
                learning_rate=0.04,
                loss_function="MAE",
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
                random_seed=42,
            ),
            "lightgbm": LGBMRegressor(
                n_estimators=350,
                num_leaves=15,
                learning_rate=0.04,
                objective="regression_l1",
                n_jobs=1,
                verbosity=-1,
                random_state=42,
            ),
            "xgboost": XGBRegressor(
                n_estimators=350,
                max_depth=5,
                learning_rate=0.04,
                objective="reg:absoluteerror",
                tree_method="hist",
                n_jobs=1,
                random_state=42,
            ),
        }
        for name, mdl in algorithms.items():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="X does not have valid feature names"
                )
                result = mdl.fit(x[fit], y[fit] - offset[fit]).predict(x[query])
            preds[mode + "/" + name] = np.clip(result + offset[query], -1, 1)
    return preds


def issue(root, site):
    if (root / "release.json").exists() or (
        root.parent / F48 / "release.json"
    ).exists():
        raise ValueError("Prior external measurement already released")
    src = {k: root / (site + "_" + k + ".npz") for k in ("early", "local")}
    bank = root / "models" / (site + "_classical.npz")
    with np.load(src["early"]) as e, np.load(src["local"]) as l, np.load(bank) as b:
        q, obs, fit, held = assay_inputs(e, l)
        ids = e["ids"]
        if not np.array_equal(ids[held], b["ids"]) or not np.array_equal(
            ids[fit], b["anchors"]
        ):
            raise ValueError("Inconsistent original conventional roster")
        declared = json.loads(bank.with_suffix(".json").read_text())
        if (
            declared["inputs"] != {k: digest(f) for k, f in src.items()}
            or digest(bank) != declared["numeric_sha256"]
        ):
            raise ValueError("Altered conventional bank or inputs")
        previous = dict(zip(b["names"], b["values"].T, strict=True))
        use = {k: e[k] for k in ("abundance", "slopes", "raw_slopes", "slope_support")}
    y = np.diff(obs, axis=1).ravel()
    fold = gene_folds(ids, "two-landmark-boost-F55", 4)
    parts = sorted([*COMMON, *ADDED])
    oof = np.full((len(ids), len(parts)), np.nan)
    test = None
    for f in (0, 1, 2, 3, -1):
        train = (fit & (fold != f)) if f >= 0 else fit
        query = (fit & (fold == f)) if f >= 0 else held
        x = feature_sets(q, use, train)["all"]
        baseline = np.diff(
            balances(q, use["slopes"], train, HOURS[site]), axis=1
        ).ravel()
        forecasts = components(x, y, baseline, train, query, originals=f >= 0)
        if f == -1:
            forecasts.update({k: previous[k] for k in COMMON})
            test = np.column_stack([forecasts[k] for k in parts])
        else:
            oof[query] = np.column_stack([forecasts[k] for k in parts])
    if not np.isfinite(oof[fit]).all() or test is None or not np.isfinite(test).all():
        raise ValueError("Incomplete out-of-fold or query field")
    weights = stack_weights(oof[fit], y[fit])
    mean_error = abs(oof[fit] - y[fit, None]).mean(0)
    best = min(range(len(parts)), key=lambda i: (mean_error[i], parts[i]))
    predictions = {n: test[:, parts.index(n)] for n in ADDED}
    predictions.update(
        {
            "oof/best": test[:, best],
            "oof/convex": test @ weights,
            "equal/mean": test.mean(1),
            "equal/median": np.median(test, axis=1),
        }
    )
    names = sorted(predictions)
    if names != boosted_names():
        raise ValueError("Invalid registered boosted field")
    dst = root / "models" / (site + "_boosted.npz")
    save_npz(
        dst,
        {
            "ids": ids[held],
            "anchors": ids[fit],
            "names": np.array(names),
            "values": np.column_stack([predictions[n] for n in names]),
            "component_names": np.array(parts),
            "oof": oof[fit],
            "oof_folds": fold[fit],
            "components": test,
            "weights": weights,
        },
    )
    save_json(
        dst.with_suffix(".json"),
        {
            "family": 55,
            "site": site,
            "task": "boosted",
            "inputs": declared["inputs"],
            "numeric_sha256": digest(dst),
            "classic_sha256": digest(bank),
            "chosen_oof_method": parts[best],
            "versions": {
                k: version(k)
                for k in ("catboost", "lightgbm", "xgboost", "scikit-learn", "scipy")
            },
            "weights": dict(zip(parts, weights.tolist(), strict=True)),
        },
    )
    print(site, len(names), len(test), parts[best], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=HOURS)
    args = cli.parse_args()
    issue(args.root, args.site)
