"""Predict a missing NCI growth measurement from paired single drugs and adjacent wells."""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from repeat_matrix import geometry, transpose


def expected_growth(a, b):
    # NCI's single-agent expectation changes regime for measured net cell loss.
    return np.where(
        (a < 0) | (b < 0),
        np.minimum(a, b),
        np.minimum(a, 100) * np.minimum(b, 100) / 100,
    )


def transpose_rich(x):
    return np.c_[transpose(x[:, :10]), x[:, 13:16], x[:, 10:13], x[:, 16:18]]


def geometry_controls(x, expectation=expected_growth):
    mono_a, mono_b = x[:, 10:13], x[:, 13:16]
    surface = expectation(mono_a[:, :, None], mono_b[:, None, :]).reshape(-1, 9)
    expected = surface[:, 4]
    delta = x[:, :8] - np.delete(surface, 4, axis=1)
    deviation = geometry(np.c_[delta, x[:, 8:10]])
    controls = {
        "expected": expected,
        "best_single": np.minimum(mono_a[:, 1], mono_b[:, 1]),
    }
    controls.update({"interaction_" + k: expected + v for k, v in deviation.items()})
    return controls


def rich_features(x):
    # Shared control intensities have different units across screens. Preserve both
    # positive means, their within-plate ratio and the unbounded observed growth values.
    refs = np.sign(x[:, 16:18]) * np.log1p(np.abs(x[:, 16:18]))
    g = geometry_controls(x)
    return np.column_stack(
        [
            x[:, :16],
            refs,
            refs[:, 0] - refs[:, 1],
            geometry(x[:, :10])["cross_mean"],
            g["expected"],
            g["interaction_coons"],
        ]
    )


def extra_columns(root, site, group):
    import pandas as pd

    folder = root if group == "released" else root / "analog"
    prefix = root / "control_metadata" / f"{site}_{group}"
    roster = pd.read_csv(
        folder / f"{site}_roster.csv.gz", usecols=["id", "center"], dtype={"id": str}
    )
    mono = pd.read_csv(str(prefix) + "_context.csv.gz").set_index(
        "center_record", verify_integrity=True
    )
    reference = pd.read_csv(str(prefix) + "_neighbor_reference.csv.gz").set_index(
        "center_record", verify_integrity=True
    )
    fields = [f"{axis}{j}_study" for axis in "ab" for j in range(3)]
    joined = mono[fields].join(
        reference[["CONTROLVALUE_from_neighbors", "TZVALUE_from_neighbors"]],
        validate="one_to_one",
    )
    table = joined.loc[roster.center].set_axis(roster.id)
    if not table.index.is_unique or not np.isfinite(table.to_numpy()).all():
        raise ValueError(f"{site} {group} nonunique or missing rich inputs")
    return table


def prep(root, site, stage):
    from repeat_matrix_analog import arrays

    x, y, anchors, query, ids, pairs, yq = arrays(root, site, stage)
    old = extra_columns(root, site, "released")
    receipt = (
        old
        if stage == "development"
        else extra_columns(root, site, "unused_pair_and_plate")
    )
    archive = dict(
        x=np.c_[x, old.loc[anchors]],
        y=y,
        anchors=anchors,
        xq=np.c_[query, receipt.loc[ids]],
        ids=ids,
        pairs=pairs,
    )
    if yq is not None:
        archive["yq"] = yq
    return archive


def classical(
    x,
    y,
    query,
    *,
    flip=transpose_rich,
    features=rich_features,
    surfaces=geometry_controls,
):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    training = np.vstack([x, flip(x)])
    queries = np.vstack([query, flip(query)])
    train_features, held_features = features(training), features(queries)
    train_bases, query_bases = surfaces(training), surfaces(queries)
    bank = {**geometry(query[:, :10]), **surfaces(query)}
    bank["single_a"] = query[:, 11]
    bank["single_b"] = query[:, 14]
    bank["archive_median"] = np.full(len(query), np.median(y))
    bank["archive_mean"] = np.full(len(query), np.mean(y))
    for label in ("direct", "expected", "interaction_coons"):
        base = 0 if label == "direct" else train_bases[label]
        offset = 0 if label == "direct" else query_bases[label]
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
            "nearest": make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(n_neighbors=35, weights="distance", n_jobs=1),
            ),
            "extra": ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=4,
                max_features=0.85,
                n_jobs=2,
                random_state=42,
            ),
            "boost": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=230,
                max_leaf_nodes=19,
                l2_regularization=1,
                random_state=42,
            ),
        }
        for name, model in models.items():
            fitted = model.fit(train_features, np.tile(y, 2) - base)
            pred = (fitted.predict(held_features) + offset).reshape(2, -1)
            bank[f"{name}/{label}"] = pred.mean(0)
    bank["trees/average"] = np.mean(
        [
            bank[f"{kind}/{label}"]
            for kind in ("boost", "extra")
            for label in ("direct", "expected", "interaction_coons")
        ],
        axis=0,
    )
    return bank


def foundation(
    x,
    y,
    query,
    weights,
    device,
    label,
    *,
    flip=transpose_rich,
    features=rich_features,
    surfaces=geometry_controls,
):
    from repeat_tabicl_regression import tabicl_predict

    order = np.random.default_rng(42).permutation(len(x))[:1024]
    train = x[order]
    held = np.vstack([query, flip(query)])
    base = 0 if label == "direct" else surfaces(train)[label]
    offset = 0 if label == "direct" else surfaces(held)[label]
    values = tabicl_predict(
        features(train),
        y[order] - base,
        features(held),
        weights,
        device,
        8,
        query_batch_size=160,
    )
    bank = {}
    for stat, arr in values.items():
        first, reverse = (arr + offset).reshape(2, -1)
        for orient, v in (
            ("original", first),
            ("transposed", reverse),
            ("averaged", (first + reverse) / 2),
        ):
            bank[f"tabicl/{label}/{orient}/{stat}"] = v
    return bank


def serialize(inputs, bank):
    values = np.column_stack(list(bank.values()))
    if values.shape != (len(inputs["ids"]), len(bank)) or not np.isfinite(values).all():
        raise ValueError("Invalid prediction shape or value")
    return dict(
        ids=inputs["ids"], anchors=inputs["anchors"], names=list(bank), values=values
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["prep", "classical", "direct", "expected", "interaction_coons"]
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--site", choices=["FF", "FG"])
    parser.add_argument("--stage", choices=["development", "confirmation"])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.task == "prep":
        payload = prep(args.root, args.site, args.stage)
    else:
        with np.load(args.inputs) as z:
            x, y, xq = z["x"], z["y"], z["xq"]
            if args.task == "classical":
                predictions = classical(x, y, xq)
            else:
                predictions = foundation(x, y, xq, args.weights, args.device, args.task)
            payload = serialize(z, predictions)
    if args.output is None:
        binary = io.BytesIO()
        np.savez_compressed(binary, **payload)
        sys.stdout.buffer.write(binary.getvalue())
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        scratch = args.output.with_suffix(".partial.npz")
        np.savez_compressed(scratch, **payload)
        scratch.rename(args.output)


if __name__ == "__main__":
    main()
