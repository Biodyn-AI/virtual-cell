"""Authenticate the F50 candidate and all associated entries before raw 12-hour access."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_mass_continuation_seal import TARGETS, check, digest, roster


def validate(original, folder, auth):
    p = folder / "f50_joint_numeric_seal.json"
    if digest(p) != auth:
        raise ValueError("Unrecognized additional forecast issue")
    receipt = json.loads(p.read_text())
    reg = json.loads((folder / "registry.json").read_text())
    if (
        reg["family"] != 50
        or reg["source_family"] != 44
        or reg["nominee"] != receipt["nominee"]
    ):
        raise ValueError("Different scientific task or nominee")
    for name, checksum in {**reg["files"], **receipt["files"]}.items():
        if digest(folder.parent / name) != checksum:
            raise ValueError("Changed issued file " + name)
    with np.load(folder / "forecasts.npz") as bank:
        check(
            bank["ids"], bank["names"], bank["targets"], bank["probs"], roster(original)
        )
        if receipt["nominee"] not in bank["names"]:
            raise ValueError("Missing registered receiving forecast")
    return receipt


def issue(original, folder):
    gate = folder / "f50_joint_numeric_seal.json"
    if gate.exists():
        raise FileExistsError(gate)
    reg = json.loads((folder / "registry.json").read_text())
    inputs = [
        folder / n
        for n in (
            "registry.json",
            "protocol.md",
            "forecasts.npz",
            "weights.json",
            "oof.npz",
        )
    ]
    inputs += sorted((folder / "repro").glob("*.py"))
    with np.load(folder / "forecasts.npz") as bank:
        check(
            bank["ids"], bank["names"], bank["targets"], bank["probs"], roster(original)
        )
        index = bank["names"].tolist().index(reg["nominee"])
        aliases = {
            t: [
                str(n)
                for n, p in zip(bank["names"], bank["probs"])
                if n != reg["nominee"]
                and np.max(np.abs(p[:, j] - bank["probs"][index, :, j])) < 1e-12
            ]
            for j, t in enumerate(TARGETS)
        }
        methods = len(bank["names"])
    # The source worker creates this directory before opening even its first held shard.
    unopened = not any(
        (original / n).exists()
        for n in (
            "source/held_test",
            "source/held.csv",
            "source/held_receipt.json",
            "scores.json",
        )
    )
    receipt = {
        "family": 50,
        "source_family": 44,
        "nominee": reg["nominee"],
        "methods": methods,
        "issued_utc": datetime.now(UTC).isoformat(),
        "prospective_at_issue": unopened,
        "old_field": "Every method in the complete original family-44 joint issue is a competitor.",
        "new_aliases": aliases,
        "held_rows": 2476,
        "files": {str(p.relative_to(folder.parent)): digest(p) for p in inputs},
    }
    gate.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    validate(original, folder, digest(gate))
    print(digest(gate), methods, "prospective", unopened, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("folder", type=Path)
    issue(**vars(cli.parse_args()))
