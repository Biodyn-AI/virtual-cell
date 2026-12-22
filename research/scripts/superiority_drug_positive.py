"""PRISM-specific positive response link, learned entirely from historical drug assays."""

import argparse
import io
import json
from pathlib import Path
import sys
import numpy as np
from superiority_drug import encode, ridge_panel, stratified_weights
from multitask_drug import hash_id


def members(x, y, t, q, qt):
    estimates = {}
    for curve in (False, True):
        a, b = encode(x, t, q, qt, True, curve)
        for strength in (4.0, 32.0, 128.0) if not curve else (32.0,):
            penalty = np.full(a.shape[1], strength)
            penalty[x.shape[1] : x.shape[1] + len(set(t))] = 4
            for scale in ("raw", "positive"):
                transformed = np.log(np.maximum(y, 1e-6)) if scale == "positive" else y
                for robust in (False, True):
                    key = f"scale_{scale}_{'robust' if robust else 'ridge'}_{'curve' if curve else 'linear'}_{strength:g}"
                    value = ridge_panel(a, transformed, b, penalty, "raw", robust)
                    estimates[key] = (
                        np.exp(np.clip(value, -15, 8)) if scale == "positive" else value
                    )
    return estimates


def calibrated(h, q):
    x, y, t, g = h["X"], h["Y"], h["tissues"], h["patients"]
    folds = np.empty(len(g), int)
    folds[np.argsort([hash_id(z) for z in g])] = np.arange(len(g)) % 4
    oof = {}
    for f in range(4):
        hold = folds == f
        for key, val in members(x[~hold], y[~hold], t[~hold], x[hold], t[hold]).items():
            oof.setdefault(key, np.empty_like(y))[hold] = val
    test = members(x, y, t, q["X"], q["tissues"])
    for k in list(test):
        residual = y - oof[k]
        fraction = np.isfinite(residual).sum(axis=0) / (
            np.isfinite(residual).sum(axis=0) + 40
        )
        test[k + "_corrected"] = test[k] + np.nanmedian(residual, axis=0) * fraction
        corrected = oof[k].copy()
        for f in range(4):
            keep = folds != f
            n = np.isfinite(residual[keep]).sum(axis=0)
            corrected[~keep] += np.nanmedian(residual[keep], axis=0) * n / (n + 40)
        oof[k + "_corrected"] = corrected
    w = stratified_weights(oof, y)
    test["native_positive"] = sum(wi * test[k] for wi, k in zip(w, oof))
    return test, {k: wi.tolist() for k, wi in zip(oof, w)}


def run(folder, stream):
    with np.load(folder / "history.npz") as h, np.load(folder / "combined.npz") as q:
        preds, w = calibrated(h, q)
        saved = {k: v.astype("float32") for k, v in preds.items()}
        saved.update(
            patients=q["patients"],
            targets=q["targets"],
            weight_json=np.array(json.dumps(w, separators=(",", ":"))),
        )
        if stream:
            buf = io.BytesIO()
            np.savez_compressed(buf, **saved)
            sys.stdout.buffer.write(buf.getvalue())
        else:
            np.savez_compressed(folder / "combined_positive.npz", **saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--stream", action="store_true")
    a = p.parse_args()
    run(a.folder, a.stream)
