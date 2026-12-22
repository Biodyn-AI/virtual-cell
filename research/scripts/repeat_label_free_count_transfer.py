"""Transfer within-laboratory count differences measured against optical calibration fields."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json, verify_forecasts
from repeat_label_free_count_models import transformed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge


def observations(fields, n_fit):
    keys = sorted(fields[0])
    x, names = transformed(fields, keys)
    center = np.median(x[:n_fit], axis=0)
    scale = np.maximum(0.12, x[:n_fit].std(axis=0))
    intrinsic = x[:, [i for i, k in enumerate(names) if k.startswith("peak_")]]
    countkeys = sorted(k for k in keys if k.startswith("native_count_"))
    if not countkeys:
        raise ValueError("Native instance counts required for transfer")
    obj = np.array([[r[k] for k in countkeys] for r in fields])
    area = np.array(
        [
            [
                r[k.replace("native_count_", "native_area_")]
                * r["source_width"]
                * r["source_height"]
                for k in countkeys
            ]
            for r in fields
        ]
    )
    valid = (obj > 0) & (area > 0)
    # The proxy carries units of log cell count up to a site-specific offset. Differences cancel that offset.
    prior = np.where(
        valid,
        0.5 * np.log2(1 + obj) + 0.5 * np.log2(1 + area),
        np.median(intrinsic, axis=1)[:, None],
    )
    return np.clip((x - center) / scale, -12, 12), np.median(prior, axis=1)


def pairs(n):
    i, j = np.triu_indices(n, 1)
    if len(i) > 192:
        sampled = np.random.default_rng(47047).choice(len(i), 192, replace=False)
        i, j = i[sampled], j[sampled]
    return np.r_[i, j], np.r_[j, i]


def contrast_bank(history, calibration, counts, receiving):
    if not history or min(len(calibration), len(receiving)) < 1:
        raise ValueError("Both historical and receiving studies are required")
    n = len(calibration)
    local_y = np.log2(1 + np.asarray(counts, float))
    xx, pp = observations(calibration + receiving, n)
    q, qo = xx[n:], pp[n:]
    x, o = xx[:n], pp[:n]
    sources = []
    for examples, original in history:
        hx, ho = observations(examples, len(examples))
        sources.append((hx, ho, np.log2(1 + np.asarray(original, float))))
    sources.append((x, o, local_y))
    paired_X = []
    paired_y = []
    paired_prior = []
    weights = []
    direct_X = []
    direct_y = []
    direct_w = []
    for sx, so, sy in sources:
        i, j = pairs(len(sy))
        paired_X.append(sx[i] - sx[j])
        paired_y.extend(sy[i] - sy[j])
        paired_prior.extend(so[i] - so[j])
        weights.extend(np.full(len(i), 96 / len(i)))
        direct_X.append(sx)
        direct_y.extend(sy - np.median(sy))
        direct_w.extend(np.full(len(sy), 24 / len(sy)))
    train = np.vstack(paired_X)
    anchor_delta = np.vstack([qrow - x for qrow in q])
    offsets = qo[:, None] - o[None, :]
    y = np.asarray(paired_y)
    optical = np.asarray(paired_prior)
    dx = np.vstack(direct_X)
    dy = np.asarray(direct_y)
    center = np.median(local_y)
    # Fixed neighbor weights calibrate each new image against the most similar available receiving anchors.
    distances = (anchor_delta**2).mean(1).reshape(len(q), n)
    bw = np.quantile(distances, 0.35, axis=1, keepdims=True)
    neighbors = np.exp(-np.minimum(45, distances / np.maximum(bw, 1e-8)))
    neighbors /= neighbors.sum(1, keepdims=True)

    def anchor_mean(diff):
        return np.sum(neighbors * (local_y[None, :] + diff.reshape(len(q), n)), axis=1)

    raw = {}
    for strength in [3, 30, 120]:
        residual = (
            Ridge(alpha=strength, fit_intercept=False)
            .fit(train, y - optical, sample_weight=weights)
            .predict(anchor_delta)
        )
        generic = (
            Ridge(alpha=strength, fit_intercept=False)
            .fit(train, y, sample_weight=weights)
            .predict(anchor_delta)
        )
        raw[f"coupled/optical_prior_{strength}"] = anchor_mean(
            offsets + residual.reshape(len(q), n)
        )
        raw[f"generic/paired_ridge_{strength}"] = anchor_mean(generic)
    raw["coupled/optical_prior"] = anchor_mean(offsets)
    raw["ablation/no_optical_prior"] = raw["generic/paired_ridge_30"]
    raw["generic/nearest"] = neighbors @ local_y
    raw["generic/local_ridge"] = Ridge(alpha=10).fit(x, local_y).predict(q)
    raw["generic/pooled_ridge"] = center + Ridge(alpha=10).fit(
        dx, dy, sample_weight=direct_w
    ).predict(q)

    def trees(design, labels, queries, sample_weights=None):
        forest = ExtraTreesRegressor(
            n_estimators=64,
            min_samples_leaf=2,
            max_features=0.65,
            n_jobs=1,
            random_state=47,
        )
        return forest.fit(design, labels, sample_weight=sample_weights).predict(queries)

    raw["generic/paired_tree"] = anchor_mean(trees(train, y, anchor_delta, weights))
    raw["coupled/optical_prior_tree"] = anchor_mean(
        offsets + trees(train, y - optical, anchor_delta, weights).reshape(len(q), n)
    )
    raw["generic/pooled_tree"] = center + trees(dx, dy, q, direct_w)
    raw["generic/local_tree"] = trees(x, local_y, q)
    # A historically learned offset can extrapolate past observed mask counts; local direct fits stabilize small shifts.
    raw["coupled/optical_local_blend"] = 0.5 * (
        raw["coupled/optical_prior_30"] + raw["generic/local_ridge"]
    )
    raw["generic/paired_local_blend"] = 0.5 * (
        raw["generic/paired_ridge_30"] + raw["generic/local_ridge"]
    )
    return {k: np.exp2(np.clip(v, 0, 30)) - 1 for k, v in raw.items()}


def history_inputs(stage, native):
    root = stage / "history"
    rows = json.loads((root / "roster.json").read_text())
    features = {}
    for r in rows:
        key = r["field"]
        features[key] = json.loads((root / (key + ".json")).read_text())
        features[key].update(
            json.loads((native / "history" / (key + ".json")).read_text())["features"]
        )
    return rows, features


def historical_bank(rows, features, exclude=None):
    return [
        (
            [features[r["field"]] for r in rows if r["site"] == lab],
            [r["count"] for r in rows if r["site"] == lab],
        )
        for lab in sorted({r["site"] for r in rows} - {exclude})
    ]


def develop(stage, native):
    rows, features = history_inputs(stage, native)
    counts = {r["field"]: r["count"] for r in rows}
    panels = []
    reference = json.loads(
        (stage / "development_handcrafted_adaptive.json").read_text()
    )
    for fold in reference["historical_panels"]:
        a, b = fold["calibration"], fold["held"]
        hist = historical_bank(rows, features, fold["site"])
        pred = contrast_bank(
            hist,
            [features[k] for k in a],
            [counts[k] for k in a],
            [features[k] for k in b],
        )
        y = np.log2(1 + np.array([counts[k] for k in b]))
        panels.append(
            {
                "site": fold["site"],
                "trial": fold["trial"],
                "calibration": a,
                "held": b,
                "mae": {
                    k: float(np.mean(np.abs(np.log2(1 + v) - y)))
                    for k, v in pred.items()
                },
                "identical": {
                    k: [
                        j
                        for j, z in pred.items()
                        if j != k and np.allclose(v, z, rtol=0, atol=1e-10)
                    ]
                    for k, v in pred.items()
                    if k.startswith("coupled/")
                },
            }
        )
    stat = {k: float(np.mean([r["mae"][k] for r in panels])) for k in panels[0]["mae"]}
    eligible = [
        k
        for k in stat
        if k.startswith("coupled/")
        and not set.intersection(*(set(r["identical"][k]) for r in panels))
    ]
    return {
        "nominee": min(eligible, key=stat.get),
        "historical_panels": panels,
        "errors": stat,
        "registered_split_sha256": digest(
            stage / "development_handcrafted_adaptive.json"
        ),
    }


def issue(stage, native, source, out, nomination, qualification):
    hist, features = history_inputs(stage, native)
    local = json.loads((source / "inputs.json").read_text())
    info = json.loads((source / "receipt.json").read_text())
    cal = [r for r in local if r["role"] == "calibration"]
    held = [r for r in local if r["role"] == "held"]
    ids = [r["field"] for r in held]
    if any("count" in r for r in held) or info["inputs_sha256"] != digest(
        source / "inputs.json"
    ):
        raise ValueError("Local image information differs")
    preds = contrast_bank(
        historical_bank(hist, features),
        [r["features"] for r in cal],
        [r["count"] for r in cal],
        [r["features"] for r in held],
    )
    out.mkdir(parents=True, exist_ok=True)
    protected_json(out / "inputs.json", local)
    p = out / "forecasts.npz"
    names = list(preds)
    values = np.array(list(preds.values()))
    nominee = json.loads(nomination.read_text())["nominee"]
    if not p.exists():
        temp = p.with_suffix(".partial.npz")
        np.savez_compressed(temp, ids=ids, names=names, values=values)
        temp.replace(p)
    if names != verify_forecasts(p, ids, nominee):
        raise ValueError("Frozen competitor roster differs")
    with np.load(p) as old:
        if not np.array_equal(old["values"], values):
            raise ValueError("Forecast values differ on replay")
    protected_json(
        out / "receipt.json",
        {
            "site": info["site"],
            "nominee": nominee,
            "forecast_sha256": digest(p),
            "inputs_sha256": digest(out / "inputs.json"),
            "nomination_sha256": digest(nomination),
            "registry_sha256": digest(stage / "source_roster.json"),
            "fields": len(ids),
            "methods": len(names),
            "native": True,
            "qualification_sha256": digest(qualification) if qualification else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("nomination", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--qualification", type=Path)
    a = p.parse_args()
    if a.inputs:
        issue(a.stage, a.native, a.inputs, a.output, a.nomination, a.qualification)
    else:
        protected_json(a.nomination, develop(a.stage, a.native))
