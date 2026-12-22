"""Run pinned recent Cellpose models and calibrate their object counts against local references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json

CHECKPOINTS = {
    "cpdino-vitb": "3ed4c06a3963ab13ff377d4e2957174aaaf637434eb031ae9931fcbfaf9a217f",
    "cpsam_v2": "0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667",
}


def measured_instances(labels, shape):
    x = np.asarray(labels)
    if (
        x.shape != tuple(shape)
        or x.ndim != 2
        or not np.issubdtype(x.dtype, np.integer)
        or x.min() < 0
    ):
        raise ValueError("Invalid source-sized mask")
    return {
        "count": int(np.count_nonzero(np.unique(x) > 0)),
        "occupied_pixels": int(np.count_nonzero(x)),
        "mask_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "mask_dtype": str(x.dtype),
    }


def calibrated_components(cal, truth, query):
    y = np.log2(1 + np.asarray(truth, float))
    out = {"raw_count": np.array([r["count"] for r in query], float)}
    for key in ["count", "occupied_pixels"]:
        x = np.log2(1 + np.asarray([r[key] for r in cal], float))
        z = np.log2(1 + np.asarray([r[key] for r in query], float))
        corrected = z + np.median(y - x)
        out["calibrated_" + key] = np.exp2(np.clip(corrected, 0, 30)) - 1
        # Independently learned log slope allows incomplete or fragmented mask recovery.
        beta = np.sum((x - x.mean()) * (y - y.mean())) / (
            np.sum((x - x.mean()) ** 2) + 1
        )
        out["ridge_" + key] = (
            np.exp2(np.clip(y.mean() + beta * (z - x.mean()), 0, 30)) - 1
        )
    return out


def segment(jump, name, device, fields):
    import torch
    from cellpose import models

    weights = jump / "current_models/weights" / name
    if digest(weights) != CHECKPOINTS[name]:
        raise ValueError("Published weights changed")
    rows = json.loads((jump / "source_roster.json").read_text())
    if fields:
        keys = set(fields)
        if not keys <= {r["id"] for r in rows}:
            raise ValueError("Requested image outside enrollment")
        rows = [r for r in rows if r["id"] in keys]
    out = jump / "current_models/measurements" / name
    pending = [r for r in rows if not (out / (r["id"] + ".json")).is_file()]
    if not pending:
        return
    torch.set_num_threads(1)
    model = models.CellposeModel(
        gpu=device != "cpu", device=torch.device(device), pretrained_model=str(weights)
    )
    for row in pending:
        rid = row["id"]
        folder = jump / "physical" / rid
        meta = json.loads((folder / "projected.json").read_text())
        with np.load(folder / "masked_brightfield.npz", allow_pickle=False) as archive:
            image = archive["brightfield"]
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        if image_hash != meta["pixels_sha256"]:
            raise ValueError("Raw optical plane differs")
        # Only the existing grayscale image enters inference. The archive's DNA channel stays inaccessible.
        masks, _, _ = model.eval(image, batch_size=1)
        p = out / (rid + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        protected_json(
            p,
            {
                "id": rid,
                "source_pixel_sha256": image_hash,
                "model": name,
                "weights_sha256": CHECKPOINTS[name],
                "backend": device,
                "torch": torch.__version__,
                **measured_instances(masks, image.shape),
            },
        )
        print(rid, flush=True)


def publish(jump, site, native, weights, device):
    from repeat_label_free_count_jump_issue import (
        direct_fields,
        published_fields,
        read_inputs,
        write_forecasts,
    )

    rows = read_inputs(jump, site, native)
    cal = [r for r in rows if r["role"] == "calibration"]
    queries = [r for r in rows if r["role"] == "held"]
    labels = [r["count"] for r in cal]
    by_id = {}
    out = jump / "stages/published_current" / str(site)
    out.mkdir(exist_ok=True, parents=True)
    for row in rows:
        rec = {}
        for model, checkpoint_sha in CHECKPOINTS.items():
            p = jump / "current_models/measurements" / model / (row["field"] + ".json")
            m = json.loads(p.read_text())
            if (
                m["weights_sha256"] != checkpoint_sha
                or m["source_pixel_sha256"] != row["pixel_sha256"]
            ):
                raise ValueError(
                    "Current instance model used a different field or weights"
                )
            rec[model] = m
            row["features"]["native_count_" + model] = m["count"]
            n = row["features"]["source_width"] * row["features"]["source_height"]
            row["features"]["native_area_" + model] = m["occupied_pixels"] / n
        by_id[row["field"]] = rec
    protected_json(out / "inputs.json", rows)
    field = {}
    for model in CHECKPOINTS:
        components = calibrated_components(
            [by_id[r["field"]][model] for r in cal],
            labels,
            [by_id[r["field"]][model] for r in queries],
        )
        field.update({model + "/" + key: v for key, v in components.items()})
    methods = [
        "raw_count",
        "calibrated_count",
        "calibrated_occupied_pixels",
        "ridge_count",
        "ridge_occupied_pixels",
    ]
    for name in methods:
        v = [field[model + "/" + name] for model in CHECKPOINTS]
        field["mean/" + name] = np.mean(v, axis=0)
        field["logmean/" + name] = (
            np.exp2(np.mean(np.log2(1 + np.asarray(v)), axis=0)) - 1
        )
    # Match the historical mixture recipes with both current individual model counts.
    nom = json.loads((jump / "nomination.json").read_text())
    with np.load(
        jump / "stages/transfer" / str(site) / "forecasts.npz", allow_pickle=False
    ) as z:
        if z["ids"].tolist() != [r["field"] for r in queries]:
            raise ValueError("Previous model physical roster differs")
        for label, name in nom["prior_choices"].items():
            old = z["values"][z["names"].tolist().index(name)]
            for model in CHECKPOINTS:
                v = field[model + "/calibrated_count"]
                field[f"{model}/calibrated_count+{label}"] = (
                    np.exp2((np.log2(1 + v) + np.log2(1 + old)) / 2) - 1
                )
    field.update(
        {
            "learned/" + k: v
            for k, v in direct_fields(cal, queries).items()
            if k.startswith(
                (
                    "original/ridge/",
                    "with_matches/ridge/",
                    "original/extra_trees/",
                    "with_matches/extra_trees/",
                    "original/forest/",
                    "with_matches/forest/",
                )
            )
        }
    )
    field.update(
        {
            "tabular/" + k: v
            for k, v in published_fields(
                rows, out, weights, ["objects", "style_pca", "full"], device
            ).items()
        }
    )
    ids = [r["field"] for r in queries]
    saved = write_forecasts(out, ids, field)
    protected_json(
        out / "coverage.json",
        {
            "fields": len(rows),
            "calibration": len(cal),
            "held": len(queries),
            "models": list(CHECKPOINTS),
            "verified_finite": True,
        },
    )
    protected_json(
        out / "receipt.json",
        {
            "site": site,
            "methods": len(field),
            "fields": len(ids),
            "forecast_sha256": digest(saved),
            "inputs_sha256": digest(out / "inputs.json"),
            "source_roster_sha256": digest(jump / "source_roster.json"),
            "coverage_sha256": digest(out / "coverage.json"),
            "publication_plan_sha256": digest(
                jump / "current_models/plan_receipt.json"
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("model", choices=[*CHECKPOINTS, "publish"])
    p.add_argument("--site", choices=[5, 10], type=int)
    p.add_argument("--native", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--field", action="append")
    a = p.parse_args()
    if a.model == "publish":
        publish(a.jump, a.site, a.native, a.weights, a.device)
    else:
        segment(a.jump, a.model, a.device, a.field)
