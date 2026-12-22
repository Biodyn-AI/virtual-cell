"""Issue time-adjusted protein forecasts and cross-fitted training predictions."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_turnover_timed import choose_weight, fit_transport, physical_controls

FOUNDATION = ("tabicl", "tabdpt")
MAIN = (
    "transport/direct",
    "transport/kinetic",
    "transport/two",
    "transport/four",
    "transport/adaptive",
    "transport/availability",
)
REF = "tabicl/direct/median"


def fold_masks(z, fold):
    fit = z["fit"]
    if fold == "full":
        return fit, ~z["role"]
    val = z["folds"] == int(fold)
    return fit & ~val, fit & val


def attach_graph(root, site, annotation):
    from repeat_turnover_complex import crossfit_graph, weighted_graph

    graph = weighted_graph(json.loads(annotation.read_text()))
    with np.load(root / "features" / f"{site}.npz") as z:
        dest = root / "graph"
        dest.mkdir(exist_ok=True)
        for fold in ("full", "0", "1", "2", "3"):
            fit, query = fold_masks(z, fold)
            if np.isfinite(z["y"][~z["role"]]).any():
                raise ValueError("Leaked held protein")
            local = crossfit_graph(z["x"], z["y"], z["ids"], z["ids"], fit, graph)
            np.savez_compressed(
                dest / f"{site}_{fold}.npz",
                local=local,
                fit=z["ids"][fit],
                query=z["ids"][query],
            )


def foundation(x, y, q, base, offset, task, weights):
    import torch

    torch.set_num_threads(2)
    if task == "tabicl":
        from repeat_tabicl_regression import tabicl_predict

        pick = np.random.default_rng(42).permutation(len(y))[:1536]
        direct = tabicl_predict(
            x[pick], y[pick], q, weights, "cpu", 8, query_batch_size=192
        )
        residual = tabicl_predict(
            x[pick],
            (y[pick] - base[pick] + 1) / 2,
            q,
            weights,
            "cpu",
            8,
            query_batch_size=192,
        )
        return {
            **{"tabicl/direct/" + k: np.clip(v, 0, 1) for k, v in direct.items()},
            **{
                "tabicl/residual/" + k: np.clip(2 * v - 1 + offset, 0, 1)
                for k, v in residual.items()
            },
        }
    from tabdpt import TabDPTRegressor, distribution_mean, distribution_median

    m = TabDPTRegressor(
        model_weight_path=str(weights),
        device="cpu",
        use_flash=False,
        compile=False,
        verbose=False,
    )
    m.fit(x, y)
    out = m.predict(
        q,
        n_ensembles=8,
        context_size=min(1536, len(y)),
        batch_size=1024,
        seed=42,
        output_type="full",
    )
    return {
        "tabdpt/direct/median": np.clip(distribution_median(out), 0, 1),
        "tabdpt/direct/mean": np.clip(distribution_mean(out), 0, 1),
    }


def numeric(x, y, fit, q, projection, rich):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = fit_transport(x, projection, y, fit, q)
    settings = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=15.0)),
        "neighbors": make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=min(25, fit.sum()), weights="distance"),
        ),
        "trees": ExtraTreesRegressor(
            n_estimators=140,
            min_samples_leaf=4,
            max_features=0.8,
            n_jobs=2,
            random_state=42,
        ),
        "boost": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, min_samples_leaf=12, random_state=42
        ),
    }
    for k, m in settings.items():
        for name, base in [("direct", np.zeros(len(x))), ("kinetic", x[:, 4])]:
            out[k + "/" + name] = np.clip(
                m.fit(rich[fit], y[fit] - base[fit]).predict(rich[q]) + base[q], 0, 1
            )
    return out


def run(root, site, task, weights):
    with np.load(root / "features" / f"{site}.npz") as z:
        for fold in (
            ("full", "0", "1", "2", "3")
            if task in ("numeric", *FOUNDATION)
            else ("full",)
        ):
            dest = root / "parts"
            dest.mkdir(exist_ok=True)
            out = dest / f"{site}_{task}_{fold}.npz"
            if out.exists():
                continue
            fit, q = fold_masks(z, fold)
            x, y = z["x"], z["y"]
            with np.load(root / "graph" / f"{site}_{fold}.npz") as g:
                if not (
                    np.array_equal(z["ids"][fit], g["fit"])
                    and np.array_equal(z["ids"][q], g["query"])
                ):
                    raise ValueError("Mismatched graph-fold genes")
                l = g["local"]
                rich = np.c_[x, np.nan_to_num(l, nan=-2.0), ~np.isfinite(l)]
            if task == "numeric":
                bank = numeric(x, y, fit, q, z["projection"], rich)
            elif task in FOUNDATION:
                bank = foundation(
                    rich[fit], y[fit], rich[q], x[fit, 4], x[q, 4], task, weights
                )
            elif task == "boosted":
                from catboost import CatBoostRegressor
                from lightgbm import LGBMRegressor
                from xgboost import XGBRegressor

                estimators = {
                    "cat": CatBoostRegressor(
                        iterations=500,
                        loss_function="MAE",
                        depth=6,
                        thread_count=2,
                        allow_writing_files=False,
                        verbose=False,
                        random_seed=42,
                    ),
                    "lightgbm": LGBMRegressor(
                        n_estimators=400,
                        learning_rate=0.04,
                        num_leaves=20,
                        objective="regression_l1",
                        verbosity=-1,
                        n_jobs=2,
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
                bank = {
                    name
                    + "/direct": np.clip(
                        model.fit(rich[fit], y[fit]).predict(rich[q]), 0, 1
                    )
                    for name, model in estimators.items()
                }
            else:
                from repeat_kumo_regression import kumo_predict
                import torch

                torch.set_num_threads(2)
                vals = kumo_predict(
                    rich[fit],
                    y[fit],
                    rich[q],
                    weights,
                    size=task.split("_")[1],
                    chunk=192,
                )
                bank = {task + "/" + k: np.clip(v, 0, 1) for k, v in vals.items()}
            v = np.column_stack(list(bank.values()))
            if not np.isfinite(v).all() or v.shape != (q.sum(), len(bank)):
                raise ValueError("Invalid prediction bank")
            scratch = out.with_suffix(".partial.npz")
            np.savez_compressed(
                scratch,
                ids=z["ids"][q],
                anchors=z["ids"][fit],
                names=np.array(list(bank)),
                values=v,
            )
            scratch.rename(out)
            print(site, task, fold, *v.shape, flush=True)


def combine(root, site):
    with np.load(root / "features" / f"{site}.npz") as z:
        oof = np.full((len(z["ids"]), 2), np.nan)
        for fold in ("0", "1", "2", "3", "full"):
            fit, q = fold_masks(z, fold)
            bank = {}
            tasks = (
                ("numeric", *FOUNDATION)
                if fold != "full"
                else (
                    "numeric",
                    *FOUNDATION,
                    "boosted",
                    "kumo_small",
                    "kumo_medium",
                    "kumo_large",
                )
            )
            for task in tasks:
                with np.load(root / "parts" / f"{site}_{task}_{fold}.npz") as b:
                    if not np.array_equal(z["ids"][q], b["ids"]) or not np.array_equal(
                        z["ids"][fit], b["anchors"]
                    ):
                        raise ValueError("Mismatched predictions")
                    if set(b["names"]) & set(bank):
                        raise ValueError("Duplicated competitor")
                    bank.update(zip(b["names"], b["values"].T))
            direct = bank[REF]
            kinetic = bank["tabicl/residual/median"]
            transport = bank["transport"]
            foundation = (direct + kinetic + bank["tabdpt/direct/median"]) / 3
            if fold != "full":
                oof[q] = np.c_[transport, foundation]
                continue
            if not np.isfinite(oof[fit]).all() or np.isfinite(oof[~fit]).any():
                raise ValueError("Incomplete training cross-fit")
            y = z["y"][fit]
            t, f = oof[fit].T
            w = choose_weight(y, t, f)
            valid = z["x"][fit, 2] < 1
            query_missing = z["x"][q, 2] < 1
            wt = np.full(q.sum(), w)
            for flag in (True, False):
                use = valid == flag
                if use.sum() >= 12:
                    wt[query_missing == flag] = choose_weight(y[use], t[use], f[use])
            bank.update(
                physical_controls(z["x"][:, 0], z["y"], fit, q, float(z["time"]))
            )
            bank["foundation/three"] = foundation
            bank["foundation/two"] = (direct + kinetic) / 2
            bank.update(
                zip(
                    MAIN,
                    [
                        (transport + direct) / 2,
                        (transport + kinetic) / 2,
                        (transport + (direct + kinetic) / 2) / 2,
                        (transport + 3 * foundation) / 4,
                        w * transport + (1 - w) * foundation,
                        wt * transport + (1 - wt) * foundation,
                    ],
                )
            )
            with np.load(root / "graph" / f"{site}_full.npz") as g:
                local = g["local"][q]
            # The prior simple half residual remains a competitor with updated gene history.
            adjustment = (
                0.5 * local[:, 4] / (3 + local[:, 4]) * np.nan_to_num(local[:, 1])
            )
            bank["complex/direct_half"] = np.clip(direct + adjustment, 0, 1)
            bank["complex/foundation_half"] = np.clip(foundation + adjustment, 0, 1)
            dest = root / "forecasts"
            dest.mkdir(exist_ok=True)
            np.savez_compressed(
                dest / f"{site}.npz",
                ids=z["ids"][q],
                anchors=z["ids"][fit],
                names=np.array(list(bank)),
                values=np.column_stack(list(bank.values())),
                oof_weights=np.array([w]),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site")
    p.add_argument(
        "task",
        choices=(
            "graph",
            "combine",
            "numeric",
            *FOUNDATION,
            "boosted",
            "kumo_small",
            "kumo_medium",
            "kumo_large",
        ),
    )
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.task == "graph":
        attach_graph(a.root, a.site, a.weights)
    elif a.task == "combine":
        combine(a.root, a.site)
    else:
        run(a.root, a.site, a.task, a.weights)
