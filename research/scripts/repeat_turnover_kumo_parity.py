"""Check official accelerator forecasts against an already frozen Cambridge CPU prediction."""

import argparse
import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np
from repeat_kumo_regression import CHECKPOINTS, REVISION, kumo_predict

FUNCTIONALS = ("median", "quantile_average")
CHUNK = 256
MAX_ERROR = 2e-5
MEAN_ERROR = 2e-6


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def masked_batch(features, bank):
    ids = features["ids"]
    train, query = features["train"], features["test"]
    if (
        train.dtype != bool
        or query.dtype != bool
        or np.any(train & query)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Ambiguous calibration or query assignments")
    if (
        not np.all(np.isnan(features["y"][query]))
        or not np.isfinite(features["y"][train]).all()
    ):
        raise ValueError("Query response leakage or missing calibration response")
    if not np.array_equal(bank["ids"], ids[query]) or not np.array_equal(
        bank["train_ids"], ids[train]
    ):
        raise ValueError("Calibration or query identities changed")
    names = bank["names"].tolist()
    if len(set(names)) != len(names) or len(bank["ids"]) < CHUNK:
        raise ValueError(
            "Incomplete original query batch or ambiguous prediction columns"
        )
    columns = [names.index("full/direct/" + label) for label in FUNCTIONALS]
    query_rows = np.flatnonzero(query)[:CHUNK]
    packet = {
        "train_x": features["full"][train],
        "train_y": features["y"][train],
        "train_ids": ids[train],
        "query_x": features["full"][query_rows],
        "query_ids": ids[query_rows],
    }
    return packet, bank["values"][:CHUNK, columns]


def compare(expected, received):
    if (
        received.shape != expected.shape
        or expected.shape != (CHUNK, len(FUNCTIONALS))
        or not np.isfinite([received, expected]).all()
    ):
        raise ValueError("Incomplete parity result")
    delta = np.abs(received - expected)
    maxima, means = delta.max(axis=0), delta.mean(axis=0)
    return {
        "passed": bool(np.all(maxima <= MAX_ERROR) and np.all(means <= MEAN_ERROR)),
        "maximum_absolute_error": dict(zip(FUNCTIONALS, maxima.tolist(), strict=True)),
        "mean_absolute_error": dict(zip(FUNCTIONALS, means.tolist(), strict=True)),
    }


def stage(root, folder, archive, site="cambridge", sizes=("small", "medium")):
    folder.mkdir(parents=True, exist_ok=True)
    features_path = root / "models" / f"{site}_features.npz"
    manifest = {
        "original_features_sha256": digest(features_path),
        "revision": REVISION,
        "estimator_count": 8,
        "seed": 42,
        "chunk": CHUNK,
        "maximum_error_bound": MAX_ERROR,
        "mean_error_bound": MEAN_ERROR,
        "source_archive_sha256": digest(archive),
        "source_files": {},
        "files": {},
        "reference_banks": {},
    }
    with tarfile.open(archive) as source:
        for member in source:
            path = member.name.split("/", 1)[-1]
            if member.isfile() and path.startswith("sdm/") and path.endswith(".py"):
                manifest["source_files"][path] = hashlib.sha256(
                    source.extractfile(member).read()
                ).hexdigest()
    if "sdm/__init__.py" not in manifest["source_files"]:
        raise ValueError("Missing official model source")
    release = root / "release.json"
    certified = {}
    if release.exists():
        certified = json.loads(release.read_text())["sha256"]
        if digest(features_path) != certified[str(features_path.relative_to(root))]:
            raise ValueError("Frozen experiment release disagrees with the fit matrix")
        manifest["original_release_sha256"] = digest(release)
    with np.load(features_path) as f:
        for i, size in enumerate(sizes):
            bank = root / "models" / f"{site}_kumo_{size}.npz"
            if certified and digest(bank) != certified[str(bank.relative_to(root))]:
                raise ValueError(
                    "Original CPU bank disagrees with the sealed experiment"
                )
            with np.load(bank) as original:
                packet, reference = masked_batch(f, original)
            if i == 0:
                np.savez_compressed(folder / "input.npz", **packet)
            target = folder / f"cpu_{size}.npz"
            np.savez_compressed(target, ids=packet["query_ids"], values=reference)
            manifest["files"][target.name] = digest(target)
            manifest["reference_banks"][size] = {
                "sha256": digest(bank),
                "checkpoint": CHECKPOINTS[size],
            }
    manifest["files"]["input.npz"] = digest(folder / "input.npz")
    manifest["calibration_genes"] = len(packet["train_y"])
    manifest["feature_count"] = packet["train_x"].shape[1]
    manifest["query_genes"] = len(packet["query_ids"])
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(folder, cache, size, device):
    manifest = json.loads((folder / "manifest.json").read_text())
    inputs = folder / "input.npz"
    if digest(inputs) != manifest["files"][inputs.name]:
        raise ValueError("Masked design changed")
    package = Path(importlib.util.find_spec("sdm").origin).parent.parent
    for name, expected in manifest["source_files"].items():
        if digest(package / name) != expected:
            raise ValueError(f"Original Kumo source differs: {name}")
    import torch

    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with np.load(inputs) as packet:
        outputs = kumo_predict(
            packet["train_x"],
            packet["train_y"],
            packet["query_x"],
            cache,
            size,
            device,
            8,
            CHUNK,
        )
        values = np.column_stack([np.clip(outputs[k], 0, 1) for k in FUNCTIONALS])
        path = folder / f"observed_{device.replace(':', '_')}_{size}.npz"
        np.savez_compressed(path, ids=packet["query_ids"], values=values)
    metadata = {
        "torch": str(torch.__version__),
        "device": device,
        "checkpoint": CHECKPOINTS[size],
        "output_sha256": digest(path),
        "gpu": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else None,
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def score(folder, forecast, size):
    manifest = json.loads((folder / "manifest.json").read_text())
    reference = folder / f"cpu_{size}.npz"
    if digest(reference) != manifest["files"][reference.name]:
        raise ValueError("Original CPU reference changed")
    with np.load(reference) as expected, np.load(forecast) as observed:
        if not np.array_equal(expected["ids"], observed["ids"]):
            raise ValueError("Receiving gene order changed")
        report = compare(expected["values"], observed["values"])
    report.update(reference_sha256=digest(reference), forecast_sha256=digest(forecast))
    print(json.dumps(report, indent=2))
    return report["passed"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    prep = sub.add_parser("stage")
    prep.add_argument("root", type=Path)
    prep.add_argument("folder", type=Path)
    prep.add_argument("archive", type=Path)
    prep.add_argument("--site", choices=("cambridge", "colorado"), default="cambridge")
    prep.add_argument(
        "--sizes", nargs="+", choices=tuple(CHECKPOINTS), default=("small", "medium")
    )
    execute = sub.add_parser("run")
    execute.add_argument("folder", type=Path)
    execute.add_argument("cache", type=Path)
    execute.add_argument("size", choices=tuple(CHECKPOINTS))
    execute.add_argument("device", choices=("cpu", "cuda"))
    review = sub.add_parser("score")
    review.add_argument("folder", type=Path)
    review.add_argument("forecast", type=Path)
    review.add_argument("size", choices=tuple(CHECKPOINTS))
    args = cli.parse_args()
    if args.operation == "stage":
        stage(args.root, args.folder, args.archive, args.site, args.sizes)
    elif args.operation == "run":
        run(args.folder, args.cache, args.size, args.device)
    else:
        raise SystemExit(0 if score(args.folder, args.forecast, args.size) else 1)
