"""Issue zero-shot public time-series medians from the sealed six-hour history."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_drug_dynamics_data import FIELDS, file_sha

ENGINES = ("chronos2", "chronos3")


def contexts(bank, series, grouped):
    if not grouped:
        return [([i], row[None, :]) for i, row in enumerate(series)]
    groups, vehicles = defaultdict(list), defaultdict(list)
    for i, key in enumerate(zip(*(bank[k] for k in ("site", "plate", "line", "drug")))):
        groups[key].append(i)
        if bank["dose"][i] == 0:
            vehicles[key[:3]].append(i)
    tasks = []
    for key, idx in groups.items():
        history = series[idx]
        if bank["dose"][idx[0]] > 0 and vehicles[key[:3]]:
            vehicle = np.median(series[vehicles[key[:3]]], axis=0)
            history = np.vstack([history, vehicle])
        tasks.append((idx, history))
    return tasks


def forecast(pipeline, bank, grouped, original_scale):
    log_prefix = bank["prefix"]
    offset = np.where(bank["site"] == "Meyer", 0.1, 1.0)
    series = (
        np.maximum(0.0, np.exp2(log_prefix) - offset[:, None])
        if original_scale
        else log_prefix
    )
    groups = contexts(bank, series.astype("float32"), grouped)
    prediction = pipeline.predict(
        [history for _, history in groups],
        prediction_length=4,
        batch_size=64,
        cross_learning=False,
    )
    median = list(pipeline.quantiles).index(0.5)
    horizon = np.full(len(log_prefix), np.nan)
    for (idx, _), output in zip(groups, prediction, strict=True):
        horizon[idx] = np.asarray(output)[: len(idx), median, -1]
    if not np.isfinite(horizon).all():
        raise ValueError("Missing public time-series forecasts")
    if original_scale:
        horizon = np.log2(np.maximum(0.0, horizon) + offset)
    return horizon - log_prefix[:, -1]


def issue(root, engine):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline
    from repeat_drug_dynamics_release import verify

    verify(root, 48)
    if (root / "joint_release.json").exists():
        raise ValueError("The primary targets have already been released")
    manifest = json.loads((root / engine / "model_manifest.json").read_text())
    expected = next(
        i["lfs"]["sha256"]
        for i in manifest["siblings"]
        if i["rfilename"] == "model.safetensors"
    )
    if file_sha(root / engine / "model/model.safetensors") != expected:
        raise ValueError("Weight digest differs from the original author manifest")
    torch.set_num_threads(2)
    pipeline = {"chronos2": Chronos2Pipeline, "chronos3": Chronos3Pipeline}[
        engine
    ].from_pretrained(
        str(root / engine / "model"), device_map="cpu", dtype=torch.float32
    )
    with np.load(root / "prefix_48.npz") as z:
        bank = dict(z)
    predictions = {}
    for grouped in [False, True]:
        for original in [False, True]:
            name = "_".join(
                [
                    engine,
                    "grouped" if grouped else "single",
                    "original" if original else "log",
                ]
            )
            predictions[name] = forecast(pipeline, bank, grouped, original)
            print(name, len(predictions[name]), flush=True)
    np.savez_compressed(root / f"{engine}_48.npz", **predictions)


def required_parts():
    parts = [
        "issue_48_seal.json",
        "prefix_48.npz",
        "forecasts_48.npz",
        "development/choice.json",
        "frozen_chronos_plan.md",
        "chronos2/source_revision.json",
        "chronos2/official.tar.gz",
        "forecasts_48_expanded.npz",
    ]
    for engine in ENGINES:
        parts.extend(
            [
                f"{engine}_48.npz",
                f"{engine}/model_manifest.json",
                f"{engine}/model/model.safetensors",
                f"{engine}/model/config.json",
            ]
        )
    return parts


def seal(root):
    from repeat_drug_dynamics_release import verify

    verify(root, 48)
    if (root / "joint_release.json").exists():
        raise ValueError("The primary targets have already been released")
    with np.load(root / "forecasts_48.npz") as bank:
        names = bank["names"].tolist()
        values = list(bank["values"])
        identity = {k: bank[k] for k in FIELDS}
    if len(names) != 50:
        raise ValueError("Original field differs")
    for engine in ENGINES:
        with np.load(root / f"{engine}_48.npz") as z:
            if len(z.files) != 4:
                raise ValueError(f"Incomplete {engine} predictions")
            names.extend(z.files)
            values.extend(z[k] for k in z.files)
    values = np.stack(values)
    if (
        len(set(names)) != 58
        or values.shape != (58, len(identity["well"]))
        or not np.isfinite(values).all()
    ):
        raise ValueError("Incomplete time-series field")
    np.savez_compressed(
        root / "forecasts_48_expanded.npz", names=names, values=values, **identity
    )
    receipt = {
        "methods": len(names),
        "rows": values.shape[1],
        "parts": {k: file_sha(root / k) for k in required_parts()},
    }
    (root / "chronos_primary_seal.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=[*ENGINES, "seal"])
    args = p.parse_args()
    if args.action == "seal":
        seal(args.root)
    else:
        issue(args.root, args.action)
