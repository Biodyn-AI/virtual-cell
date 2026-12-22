"""Issue frozen cross-laboratory predictions of masked 72-hour combination viability."""

import argparse
from pathlib import Path

import numpy as np
from repeat_matrix import features as reduced_features, geometry, transpose
from repeat_matrix_monotherapy import (
    classical,
    foundation,
    geometry_controls,
    serialize,
)

TASKS = (
    "classical",
    "boosted",
    "direct",
    "expected",
    "interaction_coons",
    "reduced",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)
NOMINEE = "blend/interaction_coons/averaged/trees"


def encode(raw):
    if raw.ndim != 2 or raw.shape[1] != 20 or not np.isfinite(raw).all():
        raise ValueError("Expected finite measured neighbors, single agents and doses")
    doses = raw[:, 14:].reshape(-1, 2, 3)
    if (doses <= 0).any() or (np.diff(doses, axis=2) <= 0).any():
        raise ValueError("Dose axes must be positive and strictly increasing")
    logs = np.log(doses)
    ratios = (logs[:, :, 1] - logs[:, :, 0]) / (logs[:, :, 2] - logs[:, :, 0])
    return np.c_[raw[:, :8], ratios.round(6), raw[:, 8:]]


def flip(x):
    return np.c_[
        transpose(x[:, :10]), x[:, 13:16], x[:, 10:13], x[:, 19:22], x[:, 16:19]
    ]


def surfaces(x):
    # Bliss acts on survival fractions in this assay. Preserve measured out-of-range values.
    return geometry_controls(x, lambda a, b: a * b / 100.0)


def rich(x):
    surface = surfaces(x)
    return np.c_[
        x[:, :16],
        np.log10(x[:, 16:]),
        geometry(x[:, :10])["cross_mean"],
        surface["expected"],
        surface["interaction_coons"],
    ]


def split(z):
    role, y, raw, ids, pairs = (z[k] for k in ("anchor", "y", "x", "ids", "pair"))
    if (
        np.isfinite(y[~role]).any()
        or len(set(ids)) != len(ids)
        or set(pairs[role]) & set(pairs[~role])
    ):
        raise ValueError(
            "Held centers, identifiers or pairs violate the registered split"
        )
    valid = np.isfinite(raw).all(axis=1)
    fit = role & valid & np.isfinite(y)
    query = ~role & valid
    return encode(raw[fit]), y[fit], ids[fit], encode(raw[query]), ids[query]


def competitors(x, y, query, task, weights):
    from repeat_tabicl_regression import tabicl_predict

    if task == "reduced":
        estimates = tabicl_predict(
            reduced_features(x[:, :10]),
            y,
            reduced_features(query[:, :10]),
            weights,
            "cpu",
            8,
            query_batch_size=160,
        )
        return {"eight_neighbors/tabicl_" + k: v for k, v in estimates.items()}
    if task == "boosted":
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        models = {
            "catboost": CatBoostRegressor(
                iterations=700,
                depth=7,
                learning_rate=0.04,
                loss_function="MAE",
                thread_count=2,
                random_seed=42,
                allow_writing_files=False,
                verbose=False,
            ),
            "lightgbm": LGBMRegressor(
                n_estimators=550,
                num_leaves=24,
                learning_rate=0.035,
                objective="regression_l1",
                verbosity=-1,
                n_jobs=2,
                random_state=42,
            ),
            "xgboost": XGBRegressor(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.035,
                n_jobs=2,
                random_state=42,
            ),
        }
        return {
            k + "/direct": m.fit(rich(x), y).predict(rich(query))
            for k, m in models.items()
        }
    if task == "tabdpt":
        from tabdpt import TabDPTRegressor, distribution_mean, distribution_median
        import torch

        torch.set_num_threads(2)
        out = {}
        for label, featurize in [
            ("rich", rich),
            ("eight_neighbors", lambda z: reduced_features(z[:, :10])),
        ]:
            model = TabDPTRegressor(
                model_weight_path=str(weights),
                device="cpu",
                use_flash=False,
                compile=False,
                verbose=False,
            )
            model.fit(featurize(x), y)
            pred = model.predict(
                featurize(query),
                n_ensembles=8,
                context_size=min(1536, len(x)),
                batch_size=192,
                seed=42,
                output_type="full",
            )
            out[label + "/tabdpt_median"] = distribution_median(pred)
            out[label + "/tabdpt_mean"] = distribution_mean(pred)
        return out
    from repeat_kumo_regression import kumo_predict
    import torch

    torch.set_num_threads(2)
    return {
        task + "/" + k: v
        for k, v in kumo_predict(
            rich(x), y, rich(query), weights, size=task.split("_")[1]
        ).items()
    }


def issue(root, site, task, weights):
    folder = root / "banks"
    folder.mkdir(exist_ok=True)
    path = folder / f"{site}_{task}.npz"
    if path.exists():
        raise FileExistsError(path)
    with np.load(root / f"{site}_inputs.npz") as z:
        x, y, anchors, query, ids = split(z)
    settings = dict(flip=flip, features=rich, surfaces=surfaces)
    if task == "classical":
        bank = classical(x, y, query, **settings)
    elif task in ("direct", "expected", "interaction_coons"):
        bank = foundation(x, y, query, weights, "cpu", task, **settings)
    else:
        bank = competitors(x, y, query, task, weights)
    payload = serialize(dict(ids=ids, anchors=anchors), bank)
    scratch = path.with_suffix(".partial.npz")
    np.savez_compressed(scratch, **payload)
    scratch.rename(path)
    print(site, task, len(anchors), len(ids), len(bank), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("Sanger", "Helsinki"))
    p.add_argument("task", choices=TASKS)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    issue(a.root, a.site, a.task, a.weights)
