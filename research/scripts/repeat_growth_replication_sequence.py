"""Issue one-step Chronos forecasts using group means and physically repeated early wells."""

import argparse
from pathlib import Path

import numpy as np
from repeat_growth_replicate import load_early
from repeat_growth_replication import roster_id
from repeat_sparse_growth_archive import save
from repeat_sparse_growth_seal import KEYS
from repeat_sparse_growth_sequence import predict


def repeat_sequences(pipeline, physical, log):
    """Pass all wells of each drug panel together, with vehicle histories from the same background."""
    if "count72" in physical:
        raise ValueError("Forecast input contains a late outcome")
    f = physical.reset_index(drop=True)
    physical_history = f[["count24", "count48"]].to_numpy(float)
    hist = np.log2(physical_history + 1) if log else physical_history
    groups = []
    for _, context in f.groupby(["site", "line", "background"], sort=False):
        controls = context[context.dose.eq(0)]
        # Keep each physical run represented once as an additional aggregate control channel.
        ctrl = [
            hist[rows.index].mean(0)
            for _, rows in controls.groupby(["plate", "acquisition"])
        ]
        for _, exposure in context.groupby("drug", sort=False):
            idx = exposure.index.to_numpy()
            block = hist[idx]
            if ctrl and (exposure.dose > 0).any():
                block = np.vstack([block, *ctrl])
            groups.append((idx, block.astype("float32")))
    predicted = pipeline.predict(
        [mat for _, mat in groups],
        prediction_length=1,
        batch_size=64,
        cross_learning=False,
    )
    col = list(pipeline.quantiles).index(0.5)
    nxt = np.full(len(f), np.nan)
    for (idx, _), part in zip(groups, predicted, strict=True):
        point = np.asarray(part, dtype=float)[: len(idx), col, -1]
        nxt[idx] = np.maximum(0, np.exp2(point) - 1 if log else point)
    if not np.isfinite(nxt).all():
        raise ValueError("Incomplete repeated-well forecasts")
    f = f.assign(forecast=nxt)
    ag = f.groupby(list(KEYS))[["forecast", "count48"]].mean()
    return {
        roster_id(k): v
        for k, v in np.log2((ag.forecast + 1) / (ag.count48 + 1)).items()
    }


def run(root, source, model, engine):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    torch.set_num_threads(2)
    pipe = (
        Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
    ).from_pretrained(
        str(model), local_files_only=True, device_map="cpu", dtype=torch.float32
    )
    raw = load_early(source / "early_nuclear_counts.csv")
    estimates = {}
    with np.load(root / "features/external.npz") as z:
        if np.isfinite(z["y_query"]).any():
            raise ValueError("Future count present")
        for use_log in (False, True):
            scale = "log" if use_log else "count"
            for grouped in (False, True):
                name = "grouped" if grouped else "single"
                estimates[f"{engine}/{name}/{scale}"] = predict(
                    pipe, z, grouped, not use_log
                )
            peers = repeat_sequences(pipe, raw, use_log)
            estimates[f"{engine}/physical_repeats/{scale}"] = np.array(
                [peers[k] for k in z["ids"]]
            )
        save(root, "external", engine, z["ids"], estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("engine", choices=("chronos2", "chronos3"))
    a = p.parse_args()
    run(a.root, a.source, a.model, a.engine)
