"""Issue native time-series forecasts and separately calibrated residuals from equal-input early tracks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_models import ridge_transfer, study_weights


def blocks(frame, coupled):
    if not coupled:
        return [np.array([j]) for j in range(len(frame))]
    work = []
    if "final_early_frame" in frame:
        # Undated historical tracks have no provably simultaneous peer.
        keys = ["study", "acquisition", "field", "final_early_frame"]
        dated = (
            pd.to_numeric(frame["final_early_frame"], errors="coerce")
            .notna()
            .to_numpy()
        )
        work.extend(np.array([j]) for j in np.flatnonzero(~dated))
        original = np.flatnonzero(dated)
        sets = [
            original[local]
            for local in frame[dated].groupby(keys, sort=True).indices.values()
        ]
    else:
        sets = frame.groupby(
            ["study", "acquisition", "well"], sort=True
        ).indices.values()
    for idx in sets:
        idx = idx[np.argsort(frame.track_id.iloc[idx].to_numpy())]
        work.extend(idx[j : j + 16] for j in range(0, len(idx), 16))
    return work


def regularize(times, values):
    """Project the early measurements to the model's nominal half-hour grid."""
    times = np.asarray(times, float)
    if times.shape != values.shape or (np.diff(times, axis=1) <= 0).any():
        raise ValueError("Invalid native observation clocks")
    rows = np.arange(len(times))
    grid = np.empty_like(values)
    for j, k in enumerate(np.linspace(0, 2, 5)):
        left = np.clip((times <= k).sum(1) - 1, 0, times.shape[1] - 2)
        right = left + 1
        fraction = (k - times[rows, left]) / (times[rows, right] - times[rows, left])
        grid[:, j] = values[rows, left] + fraction * (
            values[rows, right] - values[rows, left]
        )
    return grid


def predictors(pipe, frame, mass, original=None):
    if original is None:
        original = mass
    bank = {}
    for coupled in (False, True):
        group = blocks(frame, coupled)
        for log in (True, False):
            x = mass if log else np.exp2(mass)
            quantiles = list(pipe.quantiles)
            summaries = {
                "median": [quantiles.index(0.5)],
                "central_mean": [i for i, q in enumerate(quantiles) if 0.1 <= q <= 0.9],
            }
            history = {name: np.full(len(x), np.nan) for name in summaries}
            # Fixed multiples of the public batch size preserve native within-well group membership.
            for start in range(0, len(group), 512):
                batch = group[start : start + 512]
                inputs = [x[g].astype("float32") for g in batch]
                out = pipe.predict(
                    inputs, prediction_length=4, batch_size=64, cross_learning=False
                )
                for idx, pred in zip(batch, out, strict=True):
                    for name, used in summaries.items():
                        y = np.asarray(pred)[: len(idx), used, -1].mean(1)
                        if not log:
                            y = np.log2(np.maximum(1e-6, y))
                        history[name][idx] = y - original[idx, -1]
            for name, values in history.items():
                if not np.isfinite(values).all():
                    raise ValueError("Incomplete original time-series forecast")
                key = "/".join(
                    (
                        "within_well" if coupled else "individual",
                        "log_mass" if log else "pg",
                        name,
                    )
                )
                bank[key] = values
    return bank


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
    frame = pd.read_csv(
        root / "model_rows.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    with np.load(root / "features.npz") as z:
        training = z["train"]
        test = z["test"]
        mass = z["log_mass"]
        time = z["time"]
        x = z["full"]
        y = z["y"]
        ids = z["ids"]
    if np.isfinite(y[test]).any() or np.any(training & test):
        raise ValueError("Future label leakage")
    raw = predictors(pipe, frame, mass)
    if "Utah" in set(frame.study):
        clock_adjusted = predictors(pipe, frame, regularize(time, mass), original=mass)
        raw.update({"actual_clocks/" + n: v for n, v in clock_adjusted.items()})
    w = study_weights(frame[training].reset_index(drop=True))
    bank = {}
    for n, v in raw.items():
        bank[n] = v[test]
        bank[n + "/calibrated"] = ridge_transfer(
            x[training], y[training], x[test], v[training], v[test], w
        )
    names = sorted(bank)
    (root / "parts").mkdir(exist_ok=True)
    np.savez_compressed(
        root / "parts" / (kind + ".npz"),
        ids=ids[test],
        names=np.array(names),
        values=np.column_stack([bank[n] for n in names]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["chronos2", "chronos3"])
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    run(a.root, a.kind, a.weights)
