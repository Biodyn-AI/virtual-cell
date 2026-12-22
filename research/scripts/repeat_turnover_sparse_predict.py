"""Issue sparse isotope forecasts and learn mixture weights on held-back calibration genes."""

import argparse
from pathlib import Path

import numpy as np
from repeat_turnover_sparse_model import fold
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def calibration_weights(oof, known, sparse):
    if (
        oof.shape != (len(known), 3)
        or not np.isfinite(oof).all()
        or not np.isfinite(known).all()
    ):
        raise ValueError("Require three finite out-of-gene calibration predictions")
    # Prefer actual sparse calibration measurements when enough were recovered. Singletons
    # cannot determine the behavior of an entire laboratory's missed peptide population.
    n = int(sparse.sum())
    fraction = n / (n + 20) if (~sparse).any() else 1.0
    weight = np.where(
        sparse, fraction / max(1, n), (1 - fraction) / max(1, len(known) - n)
    )
    candidates = np.array(
        [(i / 20, j / 20, (20 - i - j) / 20) for i in range(21) for j in range(21 - i)]
    )
    err = np.average(abs(oof @ candidates.T - known[:, None]), weights=weight, axis=0)
    penalty = 0.004 * np.sqrt(25 / len(known)) * np.square(candidates - 1 / 3).sum(1)
    return candidates[np.argmin(err + penalty)]


def public(x, y, q, task, weights):
    import torch

    torch.set_num_threads(2)
    if task == "tabicl":
        from repeat_tabicl_regression import tabicl_predict

        return tabicl_predict(x, y, q, str(weights), "cpu", 8, query_batch_size=192)
    if task == "tabdpt":
        from tabdpt import TabDPTRegressor, distribution_mean, distribution_median

        model = TabDPTRegressor(
            model_weight_path=str(weights),
            device="cpu",
            use_flash=False,
            compile=False,
            verbose=False,
        )
        model.fit(x, y)
        v = model.predict(
            q,
            n_ensembles=8,
            context_size=min(1536, len(y)),
            batch_size=256,
            seed=42,
            output_type="full",
        )
        return {"mean": distribution_mean(v), "median": distribution_median(v)}
    from repeat_kumo_regression import kumo_predict

    return kumo_predict(
        x, y, q, weights, size=task.split("_")[1], n_estimators=8, chunk=256
    )


def native_models(x, y, q, raw, adj):
    out = {}
    for mode, base, finish in [("direct", 0, 0), ("residual", raw, adj)]:
        label = y - base
        scale = StandardScaler().fit(x)
        train, test = scale.transform(x), scale.transform(q)
        models = {
            **{f"ridge_{p}": Ridge(p) for p in (1.0, 10.0, 100.0)},
            **{
                f"knn_{p}": KNeighborsRegressor(
                    n_neighbors=min(len(y), p), weights="distance"
                )
                for p in (3, 15)
            },
            "forest": ExtraTreesRegressor(
                n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=1
            ),
            "hist": HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, min_samples_leaf=8, random_state=42
            ),
        }
        for name, m in models.items():
            out[name + "/" + mode] = np.clip(
                m.fit(train, label).predict(test) + finish, 0, 1
            )
    return out


def issue(root, site, roster, task, weight):
    paths = root / "models"
    tag = site + "_" + roster
    with np.load(paths / (tag + "_features.npz")) as f:
        ids, x, y, q, b, c, rb, rc, sparse, genes = (
            f[k]
            for k in (
                "ids",
                "train_X",
                "train_y",
                "test_X",
                "train_prior",
                "query_prior",
                "train_raw",
                "query_raw",
                "sparse_train",
                "train_gene",
            )
        )
    if set(genes) & set(ids):
        raise ValueError("Training and target genes overlap")
    extra = {}
    if task == "classical":
        methods = native_models(x, y, q, b, c)
        if sparse.sum() >= 4:
            methods.update(
                {
                    "sparse_only/" + k: v
                    for k, v in native_models(
                        x[sparse], y[sparse], q, b[sparse], c
                    ).items()
                }
            )
        # The held-out estimate of the kinetic bias uses independent proteins in every fold.
        out = np.empty(len(y))
        groups = np.array([fold(g + "late") % 3 for g in genes])
        for i in np.unique(groups):
            keep = groups != i
            out[~keep] = np.clip(b[~keep] + np.median(y[keep] - b[keep]), 0, 1)
        extra["oof"] = out
    elif task == "boosted":
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        methods = {}
        for mode, base, offset in (("direct", 0, 0), ("residual", b, c)):
            for name, m in {
                "catboost": CatBoostRegressor(
                    iterations=350,
                    depth=5,
                    learning_rate=0.04,
                    loss_function="MAE",
                    thread_count=2,
                    verbose=False,
                    allow_writing_files=False,
                    random_seed=42,
                ),
                "lightgbm": LGBMRegressor(
                    n_estimators=350,
                    learning_rate=0.035,
                    num_leaves=15,
                    n_jobs=2,
                    verbosity=-1,
                    random_state=42,
                    objective="regression_l1",
                ),
                "xgboost": XGBRegressor(
                    n_estimators=350,
                    max_depth=4,
                    learning_rate=0.04,
                    n_jobs=2,
                    random_state=42,
                ),
            }.items():
                methods[name + "/" + mode] = np.clip(
                    offset + m.fit(x, y - base).predict(q), 0, 1
                )
    else:
        methods = {}
        for mode, base, offset in (("direct", 0, 0), ("residual", b, c)):
            preds = public(x, y - base, q, task, weight)
            for name, v in preds.items():
                methods[f"{task}/{mode}/{name}"] = np.clip(v + offset, 0, 1)
        if task in ("tabicl", "kumo_large"):
            # Learn the primary mixture from actual out-of-fold component predictions.
            # The entire gene, including its synthetic sparse calibration example, leaves the fit.
            direct = task == "tabicl"
            groups = np.array([fold(g + "late") % 3 for g in genes])
            out = np.empty(len(y))
            for i in np.unique(groups):
                other = groups != i
                v = public(
                    x[other],
                    y[other] if direct else y[other] - b[other],
                    x[~other],
                    task,
                    weight,
                )
                out[~other] = np.clip(v["median"] + (0 if direct else b[~other]), 0, 1)
            extra["oof"] = out
            # Disable the learned reliability in both the covariates and kinetic residual.
            abl = public(x[:, :78], y if direct else y - rb, q[:, :78], task, weight)
            methods["no_reliability/" + task] = np.clip(
                abl["median"] + (0 if direct else rc), 0, 1
            )
            if task == "tabicl" and sparse.sum() >= 4:
                p = public(x[sparse], y[sparse], q, task, weight)
                methods["sparse_only/tabicl"] = np.clip(p["median"], 0, 1)
    names = sorted(methods)
    values = np.stack([methods[k] for k in names], axis=1)
    if not np.isfinite(values).all() or values.shape != (len(ids), len(names)):
        raise ValueError("Invalid sparse protein forecasts")
    np.savez_compressed(
        paths / f"{tag}_{task}.npz",
        ids=ids,
        names=np.array(names),
        values=values,
        **extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site")
    p.add_argument("roster")
    p.add_argument("task")
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    issue(a.root, a.site, a.roster, a.task, a.weights)
