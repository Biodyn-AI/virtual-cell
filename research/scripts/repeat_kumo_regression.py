"""Run the official NVIDIA Kumo Tabular regressor on a label-masked numerical matrix."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
CHECKPOINTS = {
    "small": "fc672f536501d64356036050ac2acea7e46927f7b9ad38366abe048f88e7d423",
    "medium": "daa6a17420b5aed231007e5d2f9c712abe093b4f94b3e1189b178947a95fb725",
    "large": "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421",
}


def summarize_quantiles(values):
    if values.ndim != 2 or values.shape[1] != 999 or not np.isfinite(values).all():
        raise ValueError("Expected 999 finite predictive quantiles")
    return {"median": values[:, 499], "quantile_average": values.mean(axis=1)}


def kumo_predict(
    train_x,
    train_y,
    query_x,
    cache,
    size="small",
    device="cpu",
    n_estimators=8,
    chunk=128,
):
    cache = Path(cache).resolve()
    snapshot = (
        cache
        / "models--nvidia--Kumo-Tabular"
        / "snapshots"
        / REVISION
        / size
        / "regressor.pt"
    )
    with snapshot.open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != CHECKPOINTS[size]:
            raise ValueError("Official Kumo regression checkpoint changed")
    # The official code looks up its pinned v1.0.1 tag. The caller must set the cache
    # before importing huggingface_hub if combining several previously loaded models.
    os.environ["HF_HUB_CACHE"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import pandas as pd
    import sdm
    import torch
    from huggingface_hub import constants

    if Path(constants.HF_HUB_CACHE).resolve() != cache:
        raise ValueError(
            "Set HF_HUB_CACHE to the pinned snapshot before importing models"
        )
    if (
        train_x.ndim != 2
        or query_x.ndim != 2
        or train_x.shape[1] != query_x.shape[1]
        or train_y.shape != (len(train_x),)
    ):
        raise ValueError("Different calibration and query feature schema")
    if not all(np.isfinite(v).all() for v in (train_x, train_y, query_x)):
        raise ValueError("Nonfinite numerical matrix")
    # All columns are externally encoded numeric features, including any one-hot columns.
    columns = [f"x{i}" for i in range(train_x.shape[1])]

    def table(frame):
        return sdm.TableTensor.from_pandas(
            df=frame, stypes={name: "numerical" for name in frame}, device=device
        )

    x = table(pd.DataFrame(train_x, columns=columns))
    y = table(pd.DataFrame({"target": train_y}))
    query = table(pd.DataFrame(query_x, columns=columns))
    torch.manual_seed(42)
    model = sdm.models.KumoTabular(task="regression", size=size, device=device)
    pieces = []
    with torch.inference_mode():
        model.fit(x=x, y=y, num_estimators=n_estimators)
        wanted = [f"q{i:03d}" for i in range(1, 1000)]
        for start in range(0, len(query_x), chunk):
            values = model.predict(query[start : start + chunk]).to_pandas()
            if values.columns.tolist() != wanted:
                raise ValueError("Unexpected public Kumo quantile columns")
            pieces.append(summarize_quantiles(values.to_numpy()))
    model.clear()
    return {
        k: np.concatenate([item[k] for item in pieces])
        for k in ("median", "quantile_average")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--size", choices=CHECKPOINTS, default="small")
    parser.add_argument("--estimators", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    opt = parser.parse_args()
    with np.load(opt.inputs) as z:
        predictions = kumo_predict(
            z["train_X"],
            z["train_y"],
            z["test_X"],
            opt.cache,
            opt.size,
            opt.device,
            opt.estimators,
        )
    np.savez_compressed(opt.output, **predictions)
