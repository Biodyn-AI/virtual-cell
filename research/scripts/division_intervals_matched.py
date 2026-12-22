"""Calibrate division timing intervals using a separate treatment-matched reference acquisition."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from division_intervals import ARCHIVES, interval_metrics, prefix, traces, weighted_quantiles
from fucci_division_forecast import fingerprint, past_features
from lineage_clock import load, save

RECIPROCAL = {"0303": "0403", "0403": "0303", "0304": "0305", "0305": "0304"}
METHODS = ("hybrid_symmetric", "boost", "augmented_boost", "nearest", "warped")


def orders(values):
    ordered = np.sort(values)
    # The lower rank is one-based. A small usable subgroup gets its observed extrema.
    n = len(ordered)
    i = max(0, int(np.floor(0.05 * (n + 1))) - 1)
    j = min(n - 1, int(np.ceil(0.95 * (n + 1))) - 1)
    return np.array([ordered[i], np.median(ordered), ordered[j]])


def adapted(source_time, source_medians, test_medians):
    n = len(next(iter(test_medians.values())))
    out = {"matched_age": np.tile(orders(source_time), (n, 1))}
    for k, median in source_medians.items():
        residual = orders(source_time - median)
        out[k + "_residual"] = np.maximum(0, test_medians[k][:, None] + residual)
    return out


def local_timing(reference, source_time, target):
    scale = reference.std(axis=0)
    scale[scale < 1.0e-7] = 1.0
    k = max(3, int(round(np.sqrt(len(reference)))))
    _, i = cKDTree(reference / scale).query(target / scale, k=k)
    global_time = np.tile(source_time, (len(target), 1))
    local = source_time[i]
    values = np.column_stack([global_time, local])
    weights = np.column_stack([np.ones_like(global_time) / len(reference), np.ones_like(local) / k])
    return weighted_quantiles(values, weights, (0.05, 0.5, 0.95))


def all_traces(raw, upstream):
    out = {}
    for filename in ARCHIVES.values():
        path = raw / filename
        if fingerprint(path) != upstream["file_sha256"][filename]:
            raise ValueError("Changed source archive")
        out.update({n: t for n, t in traces(path).items() if prefix(n) in RECIPROCAL})
    return out


def freeze(raw, upstream):
    tr = all_traces(raw, upstream)
    groups = {
        g: sorted((k for k in tr if prefix(k) == g), key=lambda n: hashlib.sha256(n.encode()).digest())
        for g in RECIPROCAL
    }
    output = {}
    for dest, source in RECIPROCAL.items():
        panel = {}
        for budget in ("24", "all"):
            ref = groups[source] if budget == "all" else groups[source][:24]
            by_age = {}
            for k, locked in upstream["landmarks"].items():
                age = int(k)
                index = {name: i for i, name in enumerate(locked["ids"])}
                ref_risk = [name for name in ref if name in index]
                receiving = [name for name in groups[dest] if name in index]
                src = np.array([index[n] for n in ref_risk])
                tgt = np.array([index[n] for n in receiving])
                y = np.array([(tr[n].shape[1] - 1) / 12.0 - age for n in ref_risk])
                med = np.array([locked["intervals"][key + ".pooled.90"] for key in METHODS])[:, :, 1]

                def select(ids):
                    return {m: v[ids] for m, v in zip(METHODS, med)}

                forecasts = adapted(y, select(src), select(tgt))
                features = np.array([past_features(tr[n], age) for n in ref_risk])
                other = np.array([past_features(tr[n], age) for n in receiving])
                forecasts["matched_nearest_shrunk"] = local_timing(features, y, other)
                forecasts["untreated_warped"] = np.asarray(locked["intervals"]["warped.pooled.90"])[tgt]
                forecasts["untreated_boost"] = np.asarray(locked["intervals"]["boost.pooled.90"])[tgt]
                by_age[k] = {
                    "ref_ids": ref_risk,
                    "ids": receiving,
                    "intervals": {m: v.tolist() for m, v in forecasts.items()},
                }
            panel[budget] = by_age
        output[dest] = {"source": source, "forecasts": panel}
    return {"panels": output, "file_sha256": upstream["file_sha256"]}


def score(raw, frozen):
    sources = all_traces(raw, frozen)
    report = {}
    for dest, panel in frozen["panels"].items():
        report[dest] = {}
        for budget, by_age in panel["forecasts"].items():
            ids = []
            ys = []
            methods = {}
            for k, pred in by_age.items():
                for name in pred["ids"]:
                    ids.append(name)
                    ys.append((sources[name].shape[1] - 1) / 12.0 - int(k))
                for m, v in pred["intervals"].items():
                    methods.setdefault(m, []).extend(v)
            truth = np.array(ys)
            metrics = {}
            loss = {}
            for m, v in methods.items():
                lo, mid, hi = np.array(v).T
                metrics[m] = interval_metrics(truth, lo, hi, mid, 0.1)
                loss[m] = hi - lo + 20 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
            primary = "warped_residual"
            best = min((m for m in methods if m != primary), key=lambda m: metrics[m]["mean_score_h"])
            cells, ind, cnt = np.unique(ids, return_inverse=True, return_counts=True)
            rng = np.random.default_rng(437)
            draws = rng.integers(len(cells), size=(2000, len(cells)))
            gains = {}
            for other in (best, "matched_age", "untreated_warped"):
                delta = np.bincount(ind, weights=loss[other] - loss[primary])
                estimates = delta[draws].sum(axis=1) / cnt[draws].sum(axis=1)
                gains[other] = {
                    "interval_score_gain_h": float(delta.sum() / cnt.sum()),
                    "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
                }
            report[dest][budget] = {
                "source": panel["source"],
                "unique_cells": len(cells),
                "reference_n_per_age": {a: len(v["ref_ids"]) for a, v in by_age.items()},
                "metrics": metrics,
                "primary_paired_gains": gains,
            }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("raw", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha", required=True)
    a = p.parse_args()
    if fingerprint(a.input) != a.sha:
        p.error("Wrong input identity")
    content = (freeze if a.mode == "freeze" else score)(a.raw, load(a.input))
    save(a.output, {"upstream_sha256": a.sha, **content})
    print(fingerprint(a.output))
