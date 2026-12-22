"""Issue original Chronos forecasts for the 8-hour single-cell mass task."""

import argparse
from pathlib import Path

import numpy as np
from repeat_dry_mass_chronos import regularize
from repeat_dry_mass_models import ridge_transfer
from repeat_morphology_mass_fit import read_projection
from repeat_morphology_mass_models import balanced, reference_rows


def forecast(pipe, channels):
    names = ["median", "central_mean"]
    masks = (
        [list(pipe.quantiles).index(0.5)],
        [j for j, q in enumerate(pipe.quantiles) if 0.1 <= q <= 0.9],
    )
    values = np.empty((channels.shape[0], len(names)))
    for start in range(0, len(channels), 128):
        histories = [z.astype("float32") for z in channels[start : start + 128]]
        preds = pipe.predict(
            histories, prediction_length=12, batch_size=64, cross_learning=False
        )
        for i, p in enumerate(preds):
            first = np.asarray(p)[0, :, -1]
            values[start + i] = [first[idx].mean() for idx in masks]
    return dict(zip(names, values.T, strict=True))


def run(root, kind, weights):
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(2)
    if kind == "chronos3":
        from chronos import Chronos3Pipeline

        model = Chronos3Pipeline
    else:
        model = Chronos2Pipeline
    pipe = model.from_pretrained(str(weights), device_map="cpu", dtype=torch.float32)
    frame, design, y, training, query = read_projection(root)
    ref = reference_rows(frame, training)
    idx = np.r_[ref, query]
    t = design["times"][idx]
    observed = design["log_mass"][idx]
    m = regularize(t, observed)
    area = regularize(t, design["log_area"][idx])
    position = regularize(t, design["distance"][idx])
    x = design["full"]
    w = balanced(frame.iloc[ref])
    out = {}
    for name, channels in (
        ("mass_pg", [regularize(t, np.exp2(observed))]),
        ("mass_log", [m]),
        ("mass_area_motion", [m, area, position]),
    ):
        raw = forecast(pipe, np.stack(channels, axis=1))
        for key, z in raw.items():
            raw_log = np.log2(np.maximum(z, 1e-6)) if name == "mass_pg" else z
            change = np.clip(raw_log - observed[:, -1], -6, 6)
            direct = change[len(ref) :]
            out[f"{name}/{key}"] = direct
            out[f"{name}/{key}/calibrated"] = np.clip(
                ridge_transfer(x[ref], y[ref], x[query], change[: len(ref)], direct, w),
                -6,
                6,
            )
    names = sorted(out)
    values = np.column_stack([out[n] for n in names])
    if not np.isfinite(values).all():
        raise ValueError("Missing official chronological predictions")
    dest = root / "parts"
    dest.mkdir(exist_ok=True)
    with (dest / f"{kind}.part").open("wb") as stream:
        np.savez_compressed(
            stream, ids=frame.track_id.to_numpy(str)[query], names=names, values=values
        )
    (dest / f"{kind}.part").replace(dest / f"{kind}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["chronos2", "chronos3"])
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    run(a.root, a.kind, a.weights)
