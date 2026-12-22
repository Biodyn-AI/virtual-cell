"""Vectorized updates and unchanged cold-start prediction of the 2018 CaDRReS trainer."""

import argparse
import hashlib
import io
import sys
import numpy as np


def pearson_kernel(x, train, query):
    # Training-cell-centered log expression is the input to the sample Pearson correlation.
    med = np.nanmedian(x[train], axis=0)
    full = np.where(np.isfinite(x), x, med).astype(float)
    full -= full[train].mean(axis=0)
    full -= full.mean(axis=1, keepdims=True)
    full /= np.maximum(np.linalg.norm(full, axis=1, keepdims=True), 1e-12)
    return full[query] @ full[train].T


def design(features, train, query, mode):
    rna = pearson_kernel(features["expression"], train, query)
    if mode == "rna":
        return rna
    fitness = pearson_kernel(features["x"], train, query)
    same = np.equal.outer(features["tissue"][query], features["tissue"][train]).astype(
        float
    )
    return (rna + fitness + same) / 3.0


def path(x, q, observed, epochs, dim=10, rate=0.01, seed=0):
    """Match original update order, missing masks, global mean, seed and bias transfer."""
    n, m = observed.shape
    random = np.random.RandomState(seed)
    wp = (random.rand(x.shape[1], dim) - 0.5) / 10
    wq = (np.random.RandomState(seed).rand(m, dim) - 0.5) / 10
    bp = np.zeros(n)
    bq = np.zeros(m)
    response = -observed
    mask = np.isfinite(response)
    nk = mask.sum()
    mean = np.nanmean(response)
    response = np.nan_to_num(response, nan=0.0)
    eta = rate / nk
    best = np.inf
    previous = wp, wq, bp, bq
    saved = {}

    def predict():
        return -(mean + (q @ wp) @ wq.T + bq + (q @ bp)[:, None])

    for step in range(1, max(epochs) + 1):
        estimate = mean + (x @ wp) @ wq.T + bq + bp[:, None]
        err = np.where(mask, response - estimate, 0.0)
        obj = np.sum(err * err) / nk
        if obj >= best:
            wp, wq, bp, bq = previous
            break
        best = obj
        previous = wp, wq, bp, bq
        bp = bp + eta * err.sum(1)
        bq = bq + eta * err.sum(0)
        wp = wp + eta * (x.T @ (err @ wq))
        wq = wq + eta * (err.T @ (x @ wp))
        if step in epochs:
            saved[step] = predict()
    for pos in epochs:
        if pos not in saved:
            saved[pos] = predict()
    return saved


def fit(f):
    hist = np.flatnonzero(f["training"])
    held = np.flatnonzero(~f["training"])
    y = f["y"].astype(float)
    folds = np.array(
        [
            int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 5
            for i in f["patients"][hist]
        ]
    )
    steps = [500, 2000, 10000, 25000, 50000]
    out = {}
    for mode in ["rna", "matched"]:
        nt = hist[folds != 0]
        nv = hist[folds == 0]
        tune = path(
            design(f, nt, nt, mode), design(f, nt, nv, mode), y[folds != 0], steps
        )
        errors = [
            np.nanmean(abs(tune[i] - y[folds == 0]), axis=1).mean() for i in steps
        ]
        chosen = steps[int(np.argmin(errors))]
        bank = path(
            design(f, hist, hist, mode),
            design(f, hist, held, mode),
            y,
            [3, 50000, chosen],
        )
        out[mode + "_authors"] = bank[50000]
        out[mode + "_historical_selection"] = bank[chosen]
        out[mode + "_three_steps"] = bank[3]
        out[mode + "_selected_epoch"] = np.array(chosen)
        out[mode + "_validation_errors"] = np.array(errors)
    return dict(patients=f["patients"][held], drugs=f["drugs"], **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    p.add_argument("outputs")
    a = p.parse_args()
    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if a.inputs == "-" else a.inputs
    ) as features:
        forecasts = fit(features)
    if a.outputs == "-":
        stream = io.BytesIO()
        np.savez_compressed(stream, **forecasts)
        sys.stdout.buffer.write(stream.getvalue())
    else:
        np.savez_compressed(a.outputs, **forecasts)
