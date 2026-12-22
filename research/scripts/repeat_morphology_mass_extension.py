"""Bind the separately registered family 35 to the original frozen competitors and roster."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_source import digest


def extension_payload(root, primary, issued):
    with issued.open() as f:
        ids = [r["track_id"] for r in csv.DictReader(f) if r["role"] == "test"]
    with np.load(root / "additional.npz") as b:
        names = b["names"].tolist()
        choice = b["nominee"].item()
        v = b["values"]
        if (
            b["ids"].tolist() != ids
            or choice not in names
            or len(ids) != len(set(ids))
            or len(names) != len(set(names))
            or v.shape != (len(ids), len(names))
            or not np.isfinite(v).all()
        ):
            raise ValueError("Malformed secondary cross-laboratory numerical field")
        if choice != b["candidates"][np.argmin(b["errors"])]:
            raise ValueError(
                "Secondary nominee disagrees with original calibration selection"
            )
    return {
        "family": 35,
        "primary_family": 32,
        "primary_joint_numeric_sha256": digest(primary),
        "issued_sha256": digest(issued),
        "files": {
            f: digest(root / f)
            for f in [
                "additional.npz",
                "protocol.md",
                "repeat_morphology_mass_denoise.py",
            ]
        },
        "nominee": "F35/" + choice,
        "site_count": 2,
        "issued": len(ids),
        "additional_methods": len(names),
    }


def verify(path, primary, issued, authorized):
    if (
        path is None
        or path.name != "f35_joint_numeric_seal.json"
        or digest(path) != authorized
    ):
        raise ValueError(
            "Family 35 must also issue forecasts before the shared targets open"
        )
    current = extension_payload(path.parent, primary, issued)
    if json.loads(path.read_text()) != current:
        raise ValueError("Secondary forecast changed")
    return current


def freeze(root, primary, issued):
    path = root / "f35_joint_numeric_seal.json"
    payload = (
        json.dumps(extension_payload(root, primary, issued), indent=2, sort_keys=True)
        + "\n"
    )
    if path.exists() and path.read_text() != payload:
        raise ValueError("Secondary numeric seal already fixed")
    path.write_text(payload)
    print(digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("issued", type=Path)
    a = p.parse_args()
    freeze(a.root, a.primary, a.issued)
