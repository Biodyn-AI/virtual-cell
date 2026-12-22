"""Join all fixed method predictions and authenticate the complete two-laboratory roster."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

PARTS = (
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)
TARGETS = ("original", "position")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ids, names, targets, values, issued):
    if (
        list(ids) != list(issued)
        or len(set(ids)) != len(ids)
        or list(targets) != list(TARGETS)
    ):
        raise ValueError("Different cell or endpoint order")
    if (
        not len(names)
        or len(names) != len(set(names))
        or values.shape != (len(names), len(issued), 2)
    ):
        raise ValueError("Different method or forecast shape")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid event probabilities")


def roster(folder):
    with (folder / "source/early.csv").open() as f:
        read = csv.DictReader(f)
        if set(read.fieldnames) & {
            "original",
            "position",
            "field_imaged",
            "after_field_end",
            "same_detection",
        }:
            raise ValueError("Held measurement in early file")
        rows = list(read)
    if any(int(r["landmark"]) != 8 for r in rows) or {
        s: sum(r["site"] == s for r in rows) for s in ("Utah", "York")
    } != {"Utah": 1825, "York": 651}:
        raise ValueError("Wrong original eight-hour risk sets")
    return [r["id"] for r in rows]


def validate(folder, registration, authorized):
    path = folder / "f44_joint_numeric_seal.json"
    if not authorized or digest(path) != authorized:
        raise ValueError("Unknown two-lab 12-hour issue")
    r = json.loads(path.read_text())
    if (
        r["family"] != 44
        or r["primary"] != "original"
        or r["source_registration_sha256"] != digest(registration)
    ):
        raise ValueError("Incompatible prospective source")
    for k, h in r["files"].items():
        if digest(folder / k) != h:
            raise ValueError(f"Changed sealed file {k}")
    with np.load(folder / r["forecasts"]) as z:
        check(z["ids"], z["names"], z["targets"], z["probs"], roster(folder))
        if r["nominee"] not in z["names"]:
            raise ValueError("Nominee absent")
    return r


def seal(folder):
    target = folder / "f44_joint_numeric_seal.json"
    if target.exists():
        raise FileExistsError(target)
    reg = folder / "source_registration.json"
    r = json.loads(reg.read_text())
    early = json.loads((folder / "source/early_receipt.json").read_text())
    ids = roster(folder)
    if (
        r["family"] != 44
        or early["source_registration_sha256"] != digest(reg)
        or [v for k, v in r["files"].items() if k.endswith("/protocol.md")]
        != [digest(folder / "protocol.md")]
    ):
        raise ValueError("Source protocol differs")
    files = [
        "protocol.md",
        "source_registration.json",
        "source/early_receipt.json",
        "selection.json",
        "public/rival_receipt.json",
        "public/kumo/weights_manifest.json",
    ]
    for n in ("early.csv", "calibration.csv"):
        if digest(folder / "source" / n) != early[n]["sha256"]:
            raise ValueError("Calibration or risk set differs")
        files.append("source/" + n)
    public = json.loads((folder / "public/rival_receipt.json").read_text())
    for n, h in public["files_relative_to_analyses"].items():
        if digest(folder.parent / n) != h:
            raise ValueError("Unverified public checkpoint or classifier source " + n)
    names = []
    values = []
    for part in PARTS:
        path = "parts/" + part + ".npz"
        files.append(path)
        with np.load(folder / path) as z:
            check(z["ids"], z["names"], z["targets"], z["probs"], ids)
            names.extend(z["names"].tolist())
            values.append(z["probs"])
    p = np.concatenate(values)
    check(ids, names, TARGETS, p, ids)
    nom = json.loads((folder / "selection.json").read_text())["nominee"]
    idx = names.index(nom)
    if p.shape[1] != 2476:
        raise ValueError("Missing original physical forecasts")
    np.savez_compressed(
        folder / "forecasts.npz", ids=ids, names=names, targets=TARGETS, probs=p
    )
    files.append("forecasts.npz")
    files.extend(str(x.relative_to(folder)) for x in (folder / "repro").rglob("*.py"))
    q = {
        "family": 44,
        "forecasts": "forecasts.npz",
        "primary": "original",
        "secondary": "position",
        "nominee": nom,
        "sites": {"Utah": 1825, "York": 651},
        "methods": len(names),
        "forecasts_at_eight_h": 2476,
        "source_registration_sha256": digest(reg),
        "named_aliases_by_endpoint": {
            target: [
                k
                for j, k in enumerate(names)
                if j != idx and np.max(np.abs(p[j, :, i] - p[idx, :, i])) < 1e-12
            ]
            for i, target in enumerate(TARGETS)
        },
        "files": {k: digest(folder / k) for k in files},
    }
    target.write_text(json.dumps(q, indent=2, sort_keys=True) + "\n")
    validate(folder, reg, digest(target))
    print(digest(target), nom, len(names), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    seal(cli.parse_args().folder)
