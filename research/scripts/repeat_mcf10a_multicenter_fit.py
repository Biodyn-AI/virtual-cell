"""Fit masked multicenter GR interpolation comparisons, with whole Harvard protocols held out."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mcf10a_multicenter import predict_curves


def alternating(frame):
    hidden = pd.Series(False, index=frame.index)
    for _, g in frame.groupby(["repeat", "drug"]):
        doses = np.sort(g.dose.unique())
        hidden.loc[g.index] = g.dose.isin(doses[1:-1:2])
    return (
        frame[~hidden].copy(),
        frame[hidden].drop(columns=["gr", "count"]),
        frame.loc[hidden, "gr"],
    )


def historical_examples(frame, references, label):
    allowed, queries, _ = alternating(frame)
    # A missing dose on one incomplete historical plate can be an anchor on a second plate.
    # Such rows cannot estimate blinded interpolation performance.
    eligible = pd.Series(True, index=queries.index)
    for drug, g in queries.groupby("drug"):
        a = allowed[allowed.drug.eq(drug)].dose.to_numpy()
        eligible.loc[g.index] = ~np.isclose(
            g.dose.to_numpy()[:, None], a[None, :], rtol=1e-4, atol=0
        ).any(1)
    q = queries[eligible].copy()
    if q.empty:
        raise ValueError(f"No masked historical target under {label}")
    allowed["site"] = label
    q["site"] = label
    ids, priors, x = predict_curves(allowed, q, references)
    y = frame.set_index("source_row").loc[ids].gr.to_numpy()
    return q, priors, x, y


def prepare(source, root, fold):
    donors = pd.read_csv(source / "donor.csv", float_precision="round_trip")
    protocols = donors["repeat"].str[:5]
    historical = fold in set(protocols)
    if historical:
        reference = donors[protocols.ne(fold)]
        q, methods, query, y = historical_examples(
            donors[protocols.eq(fold)], reference, fold
        )
        receiving_anchors = alternating(donors[protocols.eq(fold)])[0]
    else:
        reference = donors
        receiving_anchors = pd.read_csv(
            source / "calibration.csv", float_precision="round_trip"
        ).query("site==@fold")
        q = pd.read_csv(source / "targets.csv", float_precision="round_trip").query(
            "site==@fold"
        )
        if q.empty:
            raise ValueError(f"Unknown receiving site {fold}")
        _, methods, query = predict_curves(receiving_anchors, q, reference)
        y = np.full(len(q), np.nan)
    train = []
    labels = []
    priors = []
    units = []
    for op, participant in reference.groupby(reference["repeat"].str[:5]):
        archive = reference[reference["repeat"].str[:5].ne(op)]
        g, models, x, target = historical_examples(participant, archive, op)
        train.append(x)
        labels.append(target)
        priors.append(models["pooled/local_linear"])
        units.extend(g["repeat"].astype(str) + "|" + g.drug)
    # To learn the local error scale, the same masks can also be posed on the allowed anchors.
    # No hidden receiving row can enter these training examples.
    g, models, x, target = historical_examples(
        receiving_anchors, reference, fold + " anchors"
    )
    train.append(x)
    labels.append(target)
    priors.append(models["pooled/local_linear"])
    units.extend(g["repeat"].astype(str) + "|" + g.drug)
    names = sorted(methods)
    root.mkdir(exist_ok=True, parents=True)
    (root / "features").mkdir(exist_ok=True)
    (root / "parts").mkdir(exist_ok=True)
    np.savez_compressed(
        root / "features" / (fold + ".npz"),
        train_X=np.concatenate(train),
        train_y=np.concatenate(labels),
        train_prior=np.concatenate(priors),
        unit=np.asarray(units, str),
        test_X=query,
        test_prior=methods["pooled/local_linear"],
        source_row=q.source_row,
        y=y,
        drug=q.drug.to_numpy(str),
        repeat=q["repeat"].to_numpy(str),
    )
    np.savez_compressed(
        root / "parts" / (fold + "_native.npz"),
        ids=q.source_row,
        names=np.array(names),
        values=np.stack([methods[k] for k in names], axis=1),
    )


def issue(root, fold, engine, weights):
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    with np.load(root / "features" / (fold + ".npz")) as z:
        a, y, q, tpre, qpre, ids = (
            z[k]
            for k in (
                "train_X",
                "train_y",
                "test_X",
                "train_prior",
                "test_prior",
                "source_row",
            )
        )
    if engine == "tabicl_geometry":
        # Explicit geometry and donor anchors only, omitting response-model predictions and count controls.
        a, q = a[:, :9], q[:, :9]
    if not np.isfinite(a).all() or not np.isfinite(q).all() or not np.isfinite(y).all():
        raise ValueError("Invalid feature packet")
    estimates = {}
    for mode in ("direct", "residual"):
        label = y if mode == "direct" else y - tpre
        ref = 0 if mode == "direct" else qpre
        if engine == "classical":
            for geometry, p in [("basic", 13), ("all", a.shape[1])]:
                scaler = StandardScaler().fit(a[:, :p])
                train = scaler.transform(a[:, :p])
                query = scaler.transform(q[:, :p])
                models = {
                    **{f"ridge_{k}": Ridge(k) for k in (0.1, 10.0, 100.0)},
                    **{
                        f"knn_{k}": KNeighborsRegressor(
                            n_neighbors=min(k, len(y)), weights="distance"
                        )
                        for k in (3, 15, 51)
                    },
                    "extra_trees": ExtraTreesRegressor(
                        n_estimators=160, min_samples_leaf=3, random_state=42, n_jobs=1
                    ),
                    "random_forest": RandomForestRegressor(
                        n_estimators=160, min_samples_leaf=3, random_state=42, n_jobs=1
                    ),
                    "hist_gradient": HistGradientBoostingRegressor(
                        random_state=42, max_iter=150, l2_regularization=1.0
                    ),
                }
                for name, model in models.items():
                    estimates[f"{geometry}/{name}/{mode}"] = ref + model.fit(
                        train, label
                    ).predict(query)
        elif engine == "boosted":
            from catboost import CatBoostRegressor
            from lightgbm import LGBMRegressor
            from xgboost import XGBRegressor

            for name, m in {
                "catboost": CatBoostRegressor(
                    iterations=350,
                    depth=5,
                    learning_rate=0.04,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=2,
                    random_seed=42,
                    loss_function="MAE",
                ),
                "lightgbm": LGBMRegressor(
                    n_estimators=350,
                    num_leaves=15,
                    learning_rate=0.035,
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
                estimates[f"{name}/{mode}"] = ref + m.fit(a, label).predict(q)
        else:
            import torch

            torch.set_num_threads(2)
            if engine in ("tabicl", "tabicl_geometry"):
                from repeat_tabicl_regression import tabicl_predict

                answer = tabicl_predict(a, label, q, str(weights), "cpu", 8)
            elif engine == "tabdpt":
                from tabdpt import (
                    TabDPTRegressor,
                    distribution_mean,
                    distribution_median,
                )

                m = TabDPTRegressor(
                    model_weight_path=str(weights),
                    device="cpu",
                    use_flash=False,
                    compile=False,
                    verbose=False,
                )
                m.fit(a, label)
                pred = m.predict(
                    q,
                    n_ensembles=8,
                    context_size=min(1536, len(y)),
                    batch_size=128,
                    seed=42,
                    output_type="full",
                )
                answer = {
                    "mean": distribution_mean(pred),
                    "median": distribution_median(pred),
                }
            elif engine.startswith("kumo_"):
                from repeat_kumo_regression import kumo_predict

                answer = kumo_predict(
                    a, label, q, weights, size=engine.split("_")[1], n_estimators=8
                )
            else:
                raise ValueError(engine)
            estimates.update(
                {f"{engine}/{mode}/{k}": ref + v for k, v in answer.items()}
            )
    if not all(
        np.isfinite(v).all() and np.asarray(v).shape == (len(q),)
        for v in estimates.values()
    ):
        raise ValueError("Incomplete method output")
    names = sorted(estimates)
    np.savez_compressed(
        root / "parts" / f"{fold}_{engine}.npz",
        ids=ids,
        names=np.asarray(names),
        values=np.stack([estimates[k] for k in names], axis=1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fold")
    p.add_argument("stage")
    p.add_argument("--source", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.source, a.root, a.fold)
    else:
        issue(a.root, a.fold, a.stage, a.weights)
