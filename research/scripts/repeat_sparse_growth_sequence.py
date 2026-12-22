"""Forecast nuclear counts with published temporal models on exactly two observations."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_dynamics_chronos import contexts
from repeat_sparse_growth_archive import save


def predict(pipeline, z, grouped, raw):
    counts = np.c_[z["count24"], z["count48"]]
    history = counts if raw else np.log2(counts + 1)
    groups = contexts(z, history.astype("float32"), grouped)
    output = pipeline.predict(
        [hist for _, hist in groups],
        prediction_length=1,
        batch_size=64,
        cross_learning=False,
    )
    col = list(pipeline.quantiles).index(0.5)
    change = np.full(len(counts), np.nan)
    for (ix, _), tensor in zip(groups, output, strict=True):
        forecast = np.asarray(tensor)[: len(ix), col, -1]
        log = np.log2(np.maximum(0, forecast) + 1) if raw else forecast
        change[ix] = log - np.log2(counts[ix, -1] + 1)
    if not np.isfinite(change).all():
        raise ValueError("Incomplete sequence forecast")
    return change


def run(root, model, engine):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    torch.set_num_threads(2)
    cls = Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
    pipe = cls.from_pretrained(
        str(model), local_files_only=True, device_map="cpu", dtype=torch.float32
    )
    with np.load(root / "features/external.npz") as z:
        if np.isfinite(z["y_query"]).any():
            raise ValueError("Future count present")
        out = {}
        for grouped in (False, True):
            for raw in (False, True):
                name = "/".join(
                    [
                        engine,
                        "grouped" if grouped else "single",
                        "count" if raw else "log",
                    ]
                )
                out[name] = predict(pipe, z, grouped, raw)
        save(root, "external", engine, z["ids"], out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("engine", choices=("chronos2", "chronos3"))
    a = p.parse_args()
    run(a.root, a.model, a.engine)
