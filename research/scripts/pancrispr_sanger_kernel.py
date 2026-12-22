"""Benchmark nonlinear multi-output regression on the same Sanger landmark and control budget."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from fresh_organoid_sanger_fit import blend, local_components
from fresh_organoid_sanger_score import family_gain
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_landmark import group_folds
from pancrispr_avana_score import write


def squared_distance(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0)


def kernel_inputs(x, query):
    median = np.nanmedian(x, axis=0)
    filled = np.where(np.isfinite(x), x, median).astype(float)
    center = filled.mean(0)
    scale = np.maximum(filled.std(0), 0.035)
    train = np.clip((filled - center) / scale, -6, 6)
    q = np.clip((np.where(np.isfinite(query), query, median) - center) / scale, -6, 6)
    distances = squared_distance(train, train)[np.triu_indices(len(train), k=1)]
    positive = distances[distances > 0]
    return train, q, float(np.median(positive)) if len(positive) else 1.0


def predict_kernels(x, y, query):
    train, q, bandwidth = kernel_inputs(x, query)
    yy = np.where(np.isfinite(y), y, np.nanmedian(y, 0)).astype(float)
    mean = yy.mean(0)
    d = squared_distance(train, train) / bandwidth
    dq = squared_distance(q, train) / bandwidth
    out = {}
    for width, linear in [(0.5, False), (1, False), (2, False), (1, True)]:
        k = np.exp(-d / width)
        kq = np.exp(-dq / width)
        if linear:
            k += train @ train.T / train.shape[1]
            kq += q @ train.T / train.shape[1]
        eig, vec = np.linalg.eigh(k)
        eig = np.maximum(eig, 0)
        projected = kq @ vec
        targets = vec.T @ (yy - mean)
        for reg in (0.03, 0.3, 3):
            name = (
                "linear_plus_gaussian" if linear else "gaussian"
            ) + f"_{width}_penalty_{reg}"
            out[name] = (mean + (projected / (eig + reg)) @ targets).astype("f4")
    return out


def train(root, study, panel):
    folder = root / "analyses" / ("2026-12-05-fresh-sanger-" + study)
    dest = root / "analyses/2026-12-05-pancrispr-sanger-kernel"
    dest.mkdir(exist_ok=True)
    tag = study + "_" + panel
    receipt = dest / (tag + "_seal.json")
    if receipt.exists():
        raise FileExistsError("Challenger already sealed")
    with (
        np.load(folder / "inputs.npz") as inputs,
        np.load(folder / "forest_axis.npz") as forest,
        np.load(folder / "native_bank.npz") as native,
    ):
        # Read only identities and preexisting input features, never the source predictions in native_bank.
        genes = native["primary"] if panel == "primary" else native["genes"]
        cols = axis_map(inputs["pilot"], forest["pilot"])
        x = inputs["train_x"][:, cols]
        q = inputs["query"][:, cols]
        y = inputs["train_y"][:, axis_map(inputs["genes"], genes)]
        features = forest["features"][axis_map(forest["genes"], genes)]
        folds = group_folds(inputs["development_tissue"])
        ids = inputs["ids"]
    oof = {}
    for fold in np.unique(folds):
        held = folds == fold
        for n, p in predict_kernels(x[~held], y[~held], x[held]).items():
            if n not in oof:
                oof[n] = np.empty_like(y, dtype="f4")
            oof[n][held] = p
    future = predict_kernels(x, y, q)
    losses = {
        n: float(np.nanmean(np.nanmean(np.abs(y - p), axis=1))) for n, p in oof.items()
    }
    chosen = min(losses, key=losses.get)
    previous, original = local_components(x, y, q, features, folds)
    # The registered forest-free mixture excludes the feature list of the authored forest.
    names = [n for n in original if n != "published_features_ridge"] + list(future)
    components = {**previous, **oof}
    queries = {**original, **future}
    model = blend(
        np.stack([components[n] for n in names]),
        y,
        np.stack([queries[n] for n in names]),
    )
    predictions = {
        **future,
        "historically_selected_kernel": future[chosen],
        **{"augmented_" + key: value for key, value in model.items()},
    }
    path = dest / (tag + ".npz")
    np.savez_compressed(
        path,
        ids=ids,
        genes=genes,
        methods=list(predictions),
        values=np.stack(list(predictions.values())).astype("f4"),
    )
    write(
        receipt,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            study=study,
            panel=panel,
            chosen=chosen,
            historical_error=losses,
            source_inputs=digest(folder / "inputs.npz"),
            forecast_sha256=digest(path),
            historical=len(x),
            test=len(q),
        ),
    )


def score(root, study, panel):
    folder = root / "analyses" / ("2026-12-05-fresh-sanger-" + study)
    dest = root / "analyses/2026-12-05-pancrispr-sanger-kernel"
    tag = study + "_" + panel
    seal = json.loads((dest / (tag + "_seal.json")).read_text())
    source_seal = json.loads((folder / "forecast_seal.json").read_text())
    old = "forecast_" + panel + ".npz"
    file = dest / (tag + ".npz")
    if (
        digest(file) != seal["forecast_sha256"]
        or digest(folder / old) != source_seal["files"][old]
    ):
        raise ValueError("Frozen forecast checksum changed")
    with (
        np.load(file) as fit,
        np.load(folder / old) as earlier,
        np.load(folder / "held.npz") as test,
    ):
        ids = fit["ids"]
        genes = fit["genes"]
        np.testing.assert_equal(earlier["ids"], ids)
        np.testing.assert_equal(earlier["genes"], genes)
        y = test["fitness"][
            np.ix_(axis_map(test["ids"], ids), axis_map(test["genes"], genes))
        ]
        losses = {}
        for bank in (earlier, fit):
            for n, p in zip(bank["methods"], bank["values"]):
                losses[n] = np.nanmean(np.abs(y - p.astype(float)), axis=1)
    means = {n: float(v.mean()) for n, v in losses.items()}
    compare = {
        n: family_gain(losses, n) for n in ("augmented_quartiles", "joint_quartiles")
    }
    write(
        dest / (tag + "_scores.json"),
        dict(
            panel=panel,
            patients=len(y),
            genes=len(genes),
            measured=int(np.isfinite(y).sum()),
            mae=means,
            by_donor={n: v.tolist() for n, v in losses.items()},
            comparison=compare,
            ranking=sorted(means, key=means.get),
            candidate="augmented_quartiles",
            selected_kernel=seal["chosen"],
            forecast_sha256=digest(file),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("study", choices=["ky", "avana"])
    p.add_argument("panel", choices=["primary", "native"])
    args = p.parse_args()
    with threadpool_limits(2):
        {"train": train, "score": score}[args.stage](args.root, args.study, args.panel)
