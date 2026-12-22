"""Issue published TabICL image-summary regressions with the same local count labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json, verify_forecasts
from repeat_label_free_count_models import transformed
from repeat_tabicl_regression import tabicl_predict
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def inputs(rows, source):
    cal = [r for r in rows if r["role"] == "calibration"]
    query = [r for r in rows if r["role"] == "held"]
    if len(cal) + len(query) != len(rows) or any("count" in r for r in query):
        raise ValueError("Masked query and calibration must be distinct")
    keys = sorted(cal[0]["features"])
    x, names = transformed([r["features"] for r in cal + query], keys)
    styles = [i for i, k in enumerate(names) if k.startswith("style_")]
    nonstyle = [i for i, k in enumerate(names) if not k.startswith("style_")]
    n = len(cal)
    if source == "objects":
        x = x[:, nonstyle]
    elif source == "style_pca":
        if not styles:
            raise ValueError("Native embeddings missing")
        normal = StandardScaler().fit(x[:n, styles])
        z = normal.transform(x[:, styles])
        projection = PCA(
            n_components=min(12, n - 1, len(styles)), svd_solver="full"
        ).fit(z[:n])
        x = np.column_stack([x[:, nonstyle], projection.transform(z)])
    elif source != "full":
        raise ValueError("Unknown feature set")
    return (
        x[:n],
        np.array([r["count"] for r in cal]),
        x[n:],
        [r["field"] for r in query],
    )


def fit(stage, source, output, weights, device, specs, qualifier):
    from scipy.special import exp2

    rows = json.loads((source / "inputs.json").read_text())
    source_receipt = json.loads((source / "receipt.json").read_text())
    if source_receipt["inputs_sha256"] != digest(source / "inputs.json"):
        raise ValueError("Input dependency differs")
    output.mkdir(parents=True, exist_ok=True)
    protected_json(output / "inputs.json", rows)
    field = {}
    for spec in specs:
        x, y, q, ids = inputs(rows, spec)
        for target in ("log", "count"):
            chunk = output / f"{spec}_{target}.npz"
            if not chunk.exists():
                values = tabicl_predict(
                    x,
                    np.log2(1 + y) if target == "log" else y,
                    q,
                    weights,
                    device,
                    n_estimators=8,
                    query_batch_size=64,
                )
                pred = np.array(
                    [
                        (
                            np.maximum(0, exp2(np.clip(v, 0, 30)) - 1)
                            if target == "log"
                            else np.maximum(0, v)
                        )
                        for v in values.values()
                    ]
                )
                partial = chunk.with_suffix(".partial.npz")
                np.savez_compressed(
                    partial,
                    ids=ids,
                    names=[f"tabicl/{spec}/{target}/{k}" for k in values],
                    values=pred,
                )
                partial.replace(chunk)
            with np.load(chunk) as archive:
                if (
                    archive["ids"].tolist() != ids
                    or not np.isfinite(archive["values"]).all()
                ):
                    raise ValueError("Partial foundation method failed")
                field.update(zip(archive["names"].tolist(), archive["values"]))
    out = output / "forecasts.npz"
    nominee = "tabicl/objects/log/median"
    values = np.asarray(list(field.values()))
    if not out.exists():
        partial = out.with_suffix(".partial.npz")
        np.savez_compressed(partial, ids=ids, names=list(field), values=values)
        partial.replace(out)
    names = verify_forecasts(out, ids, nominee)
    with np.load(out) as archive:
        if names != list(field) or not np.array_equal(archive["values"], values):
            raise ValueError("Competing frozen foundation estimates")
    nomination = stage / "foundation_nomination.json"
    protected_json(
        nomination,
        {
            "nominee": nominee,
            "model_sha256": digest(weights),
            "ensembles": 8,
            "version": "2.2.1",
            "role": "comparison",
        },
    )
    protected_json(
        output / "receipt.json",
        {
            "site": source_receipt["site"],
            "nominee": nominee,
            "forecast_sha256": digest(out),
            "inputs_sha256": digest(output / "inputs.json"),
            "nomination_sha256": digest(nomination),
            "registry_sha256": digest(stage / "source_roster.json"),
            "fields": len(ids),
            "methods": len(names),
            "native": bool(any(k.startswith("native_") for k in rows[0]["features"])),
            "qualification_sha256": digest(qualifier) if qualifier else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--sources",
        nargs="+",
        choices=["objects", "style_pca", "full"],
        default=["objects", "style_pca", "full"],
    )
    p.add_argument("--qualification", type=Path)
    a = p.parse_args()
    fit(a.stage, a.inputs, a.output, a.weights, a.device, a.sources, a.qualification)
