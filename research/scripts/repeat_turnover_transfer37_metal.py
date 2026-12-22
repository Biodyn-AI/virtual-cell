"""Issue one original masked F37 Kumo bank with a size-verified Metal forward pass."""

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from repeat_kumo_regression import CHECKPOINTS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def exclusive_copy(source, destination):
    if destination.exists():
        return False
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temp:
        with source.open("rb") as original:
            shutil.copyfileobj(original, temp)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, destination)
        except FileExistsError:
            return False
    return True


def matrix_key(x, y, q, size):
    stamp = hashlib.sha256(size.encode())
    for value in (x, y, q):
        stamp.update(str((value.shape, value.dtype.str)).encode())
        stamp.update(np.ascontiguousarray(value).view("u1"))
    return stamp.hexdigest()


def parity_gate(receipt, size, wrapper):
    record = json.loads(receipt.read_text())
    if record.get("size") != size or record.get("proof", {}).get("passed") is not True:
        raise ValueError("Missing passing size-specific parity")
    if (
        record["checkpoint"] != CHECKPOINTS[size]
        or record["backend"] != digest(wrapper)
        or record["bank"] != digest(receipt.with_suffix(".npz"))
    ):
        raise ValueError("Original parity code or forecasts changed")
    return record


def run(root, site, budget, size, parity, wrapper, cache):
    if (root / "release.json").exists():
        raise ValueError("Receiving outcomes already released")
    parity_gate(parity, size, wrapper)
    code = root / "repro"
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(wrapper.parent))
    backend = importlib.import_module(wrapper.stem)
    if digest(Path(backend.__file__)) != digest(wrapper):
        raise ValueError("Incorrect accelerator implementation loaded")
    name = "kumo_" + size
    parent = root / ("models" if budget == "lower" else "peptide/models")
    bank = parent / f"{site}_{name}.npz"
    finished = bank if budget == "lower" else bank.with_suffix(".json")
    if finished.exists():
        return {"status": "original already issued", "sha256": digest(bank)}
    base = root / "checks/metal" / f"{site}_{budget}_{name}"
    out = base / "models"
    out.mkdir(parents=True, exist_ok=True)
    source = parent / (
        site + ("_features.npz" if budget == "lower" else "_peptides.npz")
    )
    for original in (
        [source] if budget == "lower" else [source, source.with_suffix(".json")]
    ):
        path = out / original.name
        if not path.exists():
            path.symlink_to(original.resolve())
        if path.resolve() != original.resolve():
            raise ValueError("Source link changed")
    src_name = (
        "repeat_turnover_multichemistry_fit"
        if budget == "lower"
        else "repeat_peptide_turnover_transfer_fit"
    )
    original = importlib.import_module(src_name)
    if digest(Path(original.__file__)) != digest(code / (src_name + ".py")):
        raise ValueError("Wrong original forecast implementation")
    archive = out / bank.name
    matrix_receipts = []

    def forecast(x, y, q, task, weight):
        if (
            task != name
            or Path(weight).resolve() != cache.resolve()
            or (root / "release.json").exists()
        ):
            raise ValueError(
                "Original computation changed or receiving labels released"
            )
        key = matrix_key(x, y, q, size)
        saved = base / (key + ".npz")
        log = saved.with_suffix(".json")
        with Path("/tmp/vcell-metal-kumo.lock").open("a") as metal_lock:
            fcntl.flock(metal_lock, fcntl.LOCK_EX)
            if not log.exists():
                values = backend.predict(x, y, q, cache, size)
                if set(values) != {"median", "quantile_average"} or any(
                    v.shape != (len(q),) or not np.isfinite(v).all()
                    for v in values.values()
                ):
                    raise ValueError("Incomplete original distribution forecast")
                save_npz(saved, values)
                save_json(
                    log,
                    {
                        "matrix": key,
                        "calibration": len(y),
                        "query": len(q),
                        "features": x.shape[1],
                        "values_sha256": digest(saved),
                        "parity_sha256": digest(parity),
                        "source_sha256": digest(source),
                        "backend": digest(wrapper),
                    },
                )
        info = json.loads(log.read_text())
        if (
            info["values_sha256"] != digest(saved)
            or info["parity_sha256"] != digest(parity)
            or info["source_sha256"] != digest(source)
        ):
            raise ValueError("Cached forecast differs from registered calculation")
        matrix_receipts.append(digest(log))
        with np.load(saved) as z:
            return dict(z)

    if not (base / "sealed.json").exists():
        import torch

        torch.set_num_threads(1)
        module = (
            original
            if budget == "lower"
            else importlib.import_module("repeat_turnover_sparse_predict")
        )
        with patch.object(module, "public", forecast):
            if budget == "lower":
                original.issue(base, site, name, cache)
            else:
                original.issue(
                    base,
                    site,
                    name,
                    cache,
                    host="Apple Metal neural forward",
                    source_root=root,
                )
        if (root / "release.json").exists():
            raise ValueError("Receiving release closed before final model archive")
        expected = (9 if size == "large" else 6) if budget == "lower" else 2
        if len(matrix_receipts) != expected:
            raise ValueError("Incomplete original designs or calibrated folds")
        save_json(
            base / "sealed.json",
            {
                "bank_sha256": digest(archive),
                "matrix_receipts": matrix_receipts,
                "implementation": digest(Path(original.__file__)),
                "parity_sha256": digest(parity),
                "full_inputs_sha256": digest(source),
            },
        )
    seal = json.loads((base / "sealed.json").read_text())
    if (
        digest(archive) != seal["bank_sha256"]
        or digest(source) != seal["full_inputs_sha256"]
    ):
        raise ValueError("Sealed bank changed")
    with np.load(source) as source_fields, np.load(archive) as predictions:
        if budget == "lower":
            cal, held = source_fields["train"], source_fields["test"]
        else:
            cal, held = original.local_rows(source_fields)
        if (
            not np.array_equal(predictions["ids"], source_fields["ids"][held])
            or not np.array_equal(
                predictions["train_ids" if budget == "lower" else "anchors"],
                source_fields["ids"][cal],
            )
            or not np.isfinite(predictions["values"]).all()
        ):
            raise ValueError("Wrong original calibration or query identity")
    active = subprocess.check_output(["ps", "-axo", "command="], text=True)
    cpu = f"repeat_turnover_transfer37_fit.py {root} {site} {budget} {name}"
    if cpu in active or (root / "release.json").exists():
        return {
            "status": "accelerator bank sealed separately; official writer active or closed",
            "sha256": digest(archive),
        }
    exclusive_copy(archive, bank)
    if budget == "peptide" and digest(archive) == digest(bank):
        exclusive_copy(archive.with_suffix(".json"), bank.with_suffix(".json"))
    return {
        "status": "issued"
        if digest(bank) == digest(archive)
        else "original writer retained",
        "archive": digest(archive),
        "official": digest(bank),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "site", choices=("cambridge", "nagoya", "cambridge_gc7", "nagoya_ko")
    )
    cli.add_argument("budget", choices=("lower", "peptide"))
    cli.add_argument("size", choices=tuple(CHECKPOINTS))
    cli.add_argument("parity", type=Path)
    cli.add_argument("wrapper", type=Path)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    task_lock = (
        args.root / "checks/metal" / f"{args.site}_{args.budget}_{args.size}.lock"
    )
    task_lock.parent.mkdir(exist_ok=True, parents=True)
    with task_lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        status = run(
            args.root.resolve(),
            args.site,
            args.budget,
            args.size,
            args.parity,
            args.wrapper,
            args.cache,
        )
    print(json.dumps(status, indent=2))
