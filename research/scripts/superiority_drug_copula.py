"""Estimate conditional drug-response quantiles on the original PRISM assay scale."""

import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from multitask_drug import hash_id
from superiority_drug import encode, ridge_panel, stratified_weights
from superiority_drug_positive import members


def normal_scores(history, new):
    a = np.full_like(history, np.nan, dtype=float)
    b = np.full_like(new, np.nan, dtype=float)
    for j in range(history.shape[1]):
        good = np.isfinite(history[:, j])
        valid = np.isfinite(new[:, j])
        v = history[good, j]
        if not len(v):
            continue
        grades = ndtri((rankdata(v) - 0.5) / len(v))
        a[good, j] = grades
        unique, first = np.unique(v, return_index=True)
        b[valid, j] = np.interp(new[valid, j], unique, grades[first])
    return a, b


def to_physical(history, z):
    out = np.empty_like(z)
    for j in range(history.shape[1]):
        v = np.sort(history[np.isfinite(history[:, j]), j])
        quantiles = (np.arange(len(v)) + 0.5) / len(v)
        out[:, j] = np.interp(ndtr(z[:, j]), quantiles, v)
    return out


def copula_members(x, y, t, q, qt):
    out = members(x, y, t, q, qt)
    train, new = normal_scores(x, q)
    yz, _ = normal_scores(y, y[:1])
    for curve in (False, True):
        a, b = encode(train, t, new, qt, True, curve)
        for strength in (4.0, 32.0, 128.0) if not curve else (32.0,):
            penalty = np.repeat(strength, a.shape[1])
            penalty[x.shape[1] : x.shape[1] + len(set(t))] = 4
            for robust in (False, True):
                key = f"copula_{'curve' if curve else 'linear'}_{'robust' if robust else 'ridge'}_{strength:g}"
                estimate = ridge_panel(a, yz, b, penalty, "raw", robust)
                out[key] = to_physical(y, estimate)
    return out


def predict(h, q):
    x, y, t, g = h["X"], h["Y"], h["tissues"], h["patients"]
    folds = np.empty(len(g), int)
    folds[np.argsort([hash_id(v) for v in g])] = np.arange(len(g)) % 4
    oof = {}
    for f in range(4):
        hold = folds == f
        for key, val in copula_members(
            x[~hold], y[~hold], t[~hold], x[hold], t[hold]
        ).items():
            oof.setdefault(key, np.empty_like(y))[hold] = val
    test = copula_members(x, y, t, q["X"], q["tissues"])
    offsets = {}
    for key in list(oof):
        resid = y - oof[key]
        n = np.isfinite(resid).sum(axis=0)
        offset = np.nanmedian(resid, axis=0) * n / (n + 40)
        offsets[key] = offset.tolist()
        test[key + "_corrected"] = test[key] + offset
        adjusted = oof[key].copy()
        for f in range(4):
            keep = folds != f
            nn = np.isfinite(resid[keep]).sum(axis=0)
            adjusted[~keep] += np.nanmedian(resid[keep], axis=0) * nn / (nn + 40)
        oof[key + "_corrected"] = adjusted
    w = {}
    for name, subset in [
        (
            "native_positive",
            {k: v for k, v in oof.items() if not k.startswith("copula")},
        ),
        ("adapted_copula", oof),
    ]:
        weights = stratified_weights(subset, y)
        test[name] = sum(wi * test[k] for wi, k in zip(weights, subset))
        w[name] = {k: wi.tolist() for k, wi in zip(subset, weights)}
    return test, dict(weights=w, offsets=offsets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--stream", action="store_true")
    a = p.parse_args()
    with (
        np.load(a.folder / "history.npz") as h,
        np.load(a.folder / "combined.npz") as q,
    ):
        bank, cal = predict(h, q)
        saved = {k: v.astype("float32") for k, v in bank.items()}
        saved.update(
            patients=q["patients"],
            targets=q["targets"],
            weight_json=np.array(json.dumps(cal, separators=(",", ":"))),
        )
        if a.stream:
            buf = io.BytesIO()
            np.savez_compressed(buf, **saved)
            sys.stdout.buffer.write(buf.getvalue())
        else:
            np.savez_compressed(a.folder / "combined_copula.npz", **saved)
