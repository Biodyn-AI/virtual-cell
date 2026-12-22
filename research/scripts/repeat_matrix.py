"""Interpolate an internal assay measurement from its eight surrounding observations."""

import numpy as np


def transpose(x):
    return x[:, [0, 3, 5, 1, 6, 2, 4, 7, 9, 8]]


def geometry(x):
    ll, lm, lh, ml, mh, hl, hm, hh, a, b = x.T
    along_a = (1 - a) * lm + a * hm
    along_b = (1 - b) * ml + b * mh
    corners = (1 - a) * ((1 - b) * ll + b * lh) + a * ((1 - b) * hl + b * hh)
    return dict(
        along_a=along_a,
        along_b=along_b,
        bilinear=corners,
        cross_mean=(along_a + along_b) / 2,
        coons=along_a + along_b - corners,
        median=np.median(x[:, :8], axis=1),
        cross_median=np.median(x[:, [1, 3, 4, 6]], axis=1),
    )


def features(x):
    basis = geometry(x)
    around = x[:, :8]
    return np.column_stack(
        [
            x,
            *basis.values(),
            np.ptp(around, axis=1),
            around.std(1),
            basis["along_a"] - basis["along_b"],
            basis["cross_mean"] - basis["bilinear"],
        ]
    )


def baseline(x, kind):
    return np.zeros(len(x)) if kind == "direct" else geometry(x)[kind]


def fit_equivariant(model, x, y, query, kind):
    # The same two physical compounds can be listed in either order. The
    # transposed copy carries no extra independent outcome.
    augmented = np.concatenate([x, transpose(x)])
    model.fit(features(augmented), np.tile(y, 2) - baseline(augmented, kind))
    pair = np.concatenate([query, transpose(query)])
    estimates = model.predict(features(pair)) + baseline(pair, kind)
    return estimates.reshape(2, -1).mean(0)


def statistical(x, y, query):
    from sklearn.linear_model import Ridge, HuberRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        RandomForestRegressor,
        HistGradientBoostingRegressor,
    )
    from sklearn.kernel_ridge import KernelRidge

    bank = geometry(query)
    bank["calibration_median"] = np.full(len(query), np.median(y))
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
        "huber": make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000)),
        "rbf": make_pipeline(
            StandardScaler(), KernelRidge(kernel="rbf", gamma=0.024, alpha=0.12)
        ),
        "extra": ExtraTreesRegressor(
            n_estimators=150,
            max_features=0.8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
        "forest": RandomForestRegressor(
            n_estimators=150,
            max_features=0.85,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=1,
        ),
        "boost_mean": HistGradientBoostingRegressor(
            max_iter=160,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            l2_regularization=1,
            random_state=42,
        ),
        "boost_abs": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=160,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            l2_regularization=1,
            random_state=42,
        ),
    }
    for kind in ("direct", "cross_mean", "coons"):
        for name, model in models.items():
            bank[name + "_" + kind] = fit_equivariant(model, x, y, query, kind)
    bank["tree_average"] = np.mean(
        [
            bank[name + "_" + kind]
            for name in ("extra", "forest", "boost_mean", "boost_abs")
            for kind in ("direct", "cross_mean", "coons")
        ],
        axis=0,
    )
    return bank


def boosting(x, y, query):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    estimators = {
        "catboost": CatBoostRegressor(
            iterations=350,
            depth=5,
            learning_rate=0.045,
            loss_function="MAE",
            random_seed=42,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=220,
            num_leaves=12,
            objective="regression_l1",
            verbosity=-1,
            learning_rate=0.035,
            n_jobs=2,
            random_state=42,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.045,
            objective="reg:squarederror",
            subsample=0.9,
            reg_lambda=2,
            n_jobs=2,
            random_state=42,
        ),
    }
    bank = {}
    for kind in ("direct", "cross_mean", "coons"):
        for name, model in estimators.items():
            bank[name + "_" + kind] = fit_equivariant(model, x, y, query, kind)
    bank["boosted_average"] = np.mean(list(bank.values()), axis=0)
    return bank


def foundation(x, y, query, weights, device):
    from repeat_tabicl_regression import tabicl_predict
    import sys

    bank = {}
    for symmetry in ("original", "equivariant"):
        train = x if symmetry == "original" else np.concatenate([x, transpose(x)])
        test = (
            query
            if symmetry == "original"
            else np.concatenate([query, transpose(query)])
        )
        target = y if symmetry == "original" else np.tile(y, 2)
        for kind in ("direct", "cross_mean", "coons"):
            predictions = tabicl_predict(
                features(train),
                target - baseline(train, kind),
                features(test),
                weights,
                device,
                8,
                query_batch_size=192,
            )
            for summary, values in predictions.items():
                estimates = values + baseline(test, kind)
                bank[f"tabicl_{symmetry}_{kind}_{summary}"] = estimates.reshape(
                    -1, len(query)
                ).mean(0)
            print(symmetry, kind, flush=True, file=sys.stderr)
    bank["foundation_median_average"] = np.mean(
        [
            bank[f"tabicl_equivariant_{k}_median"]
            for k in ("direct", "cross_mean", "coons")
        ],
        axis=0,
    )
    return bank


def run(stream, method, weights, device):
    import io

    with np.load(io.BytesIO(stream.read())) as archive:
        x, y, role, ids = (archive[k] for k in ("x", "y", "anchor", "ids"))
    if (
        np.isfinite(y[~role]).any()
        or x.shape != (len(y), 10)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid masked measurement panel")
    good = np.isfinite(x).all(1)
    fit = role & good & np.isfinite(y)
    held = (~role) & good
    train, query = x[fit], x[held]
    if method == "foundation":
        bank = foundation(train, y[fit], query, weights, device)
    elif method == "boosting":
        bank = boosting(train, y[fit], query)
    else:
        bank = statistical(train, y[fit], query)
    names = sorted(bank)
    values = np.column_stack([bank[n] for n in names])
    if not np.isfinite(values).all():
        raise ValueError("A method returned nonfinite data")
    return dict(ids=ids[held], anchors=ids[fit], names=np.array(names), values=values)


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["statistical", "boosting", "foundation"])
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    np.savez_compressed(
        sys.stdout.buffer,
        **run(sys.stdin.buffer, args.method, args.weights, args.device),
    )
