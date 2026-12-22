"""Fix input matrices and run label-blind public RNA regressors."""

import argparse
import json
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_public import save_bank
from repeat_erk_pulse_source import digest
from repeat_kumo_regression import CHECKPOINTS
from repeat_rna_reference import PUBLIC, groups, reference_design, target_modes


def prepare(root, parent):
    registration = json.loads((root / "registration.json").read_text())
    parent_registry = parent / "packet_registry.json"
    physical = parent / "inputs/physical_packet.npz"
    rates = root / "repro/external_native_rates.csv.gz"
    if (
        digest(parent_registry) != registration["parent_inputs"]
        or digest(physical)
        != json.loads(parent_registry.read_text())["packets"]["physical_packet"]
        or digest(rates) != registration["rates"]
        or digest(root / "registered_plan.md") != registration["plan"]
    ):
        raise ValueError("The fixed reference material or receiving cohort changed")
    with np.load(physical) as p:
        design = reference_design(p, pd.read_csv(rates).set_index("gene"))
        design["train_ids"], design["query_ids"] = p["train_ids"], p["query_ids"]
    out = root / "inputs"
    out.mkdir(exist_ok=True)
    path = out / "public_packet.npz"
    if path.exists():
        with np.load(path) as old:
            if set(old.files) != set(design) or any(
                not np.array_equal(old[k], v) for k, v in design.items()
            ):
                raise ValueError(
                    "Existing public packet differs from the frozen design"
                )
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **design)
    immutable(
        root / "public_registry.json",
        {
            "registration": digest(root / "registration.json"),
            "packet": digest(path),
            "fit": len(design["train_ids"]),
            "queries": len(design["query_ids"]),
            "features": design["train_X"].shape[1],
            "sites": {
                s: np.bincount(
                    design["query_coverage"][design["query_sites"] == s], minlength=3
                ).tolist()
                for s in np.unique(design["query_sites"])
            },
        },
    )
    return design


def issue(root, engine, weights):
    from repeat_turnover_sparse_predict import public

    path = root / "inputs/public_packet.npz"
    reg = json.loads((root / "public_registry.json").read_text())
    if (
        digest(path) != reg["packet"]
        or digest(root / "registration.json") != reg["registration"]
    ):
        raise ValueError("Changed public RNA inputs")
    with np.load(path) as packet:
        d = dict(packet)
    checksum = (
        CHECKPOINTS[engine[5:]] if engine.startswith("kumo_") else digest(weights)
    )
    all_preds = {}
    for site, fit, test in groups(d):
        scope = "pooled" if site == "pooled" else "site"
        for mode, target, offset in target_modes(d, fit, test):
            part = root / "public_parts" / engine / (site + "_" + mode + ".npz")
            if not part.exists():
                pred = public(
                    d["train_X"][fit], target, d["query_X"][test], engine, weights
                )
                save_bank(
                    part,
                    d["query_ids"][test],
                    {
                        f"reference_public/{scope}/{engine}/{mode}/{k}": np.clip(
                            v + offset, 0, 1
                        )
                        for k, v in pred.items()
                    },
                    train_ids=d["train_ids"][fit],
                    packet=reg["packet"],
                    weights=checksum,
                )
            with np.load(part) as z:
                if (
                    not np.array_equal(z["ids"], d["query_ids"][test])
                    or not np.array_equal(z["train_ids"], d["train_ids"][fit])
                    or str(z["packet"]) != reg["packet"]
                    or str(z["weights"]) != checksum
                ):
                    raise ValueError("Saved public inputs or weights differ")
                for name, value in zip(z["names"], z["values"].T, strict=True):
                    all_preds.setdefault(name, np.full(len(test), np.nan))[test] = value
            print(engine, site, mode, int(test.sum()), flush=True)
    dest = root / "parts" / (engine + ".npz")
    save_bank(dest, d["query_ids"], all_preds)
    from datetime import datetime

    immutable(
        dest.with_suffix(".json"),
        {
            "bank": digest(dest),
            "registration": reg["registration"],
            "public_registry": digest(root / "public_registry.json"),
            "weights": checksum,
            "methods": len(all_preds),
            "queries": len(d["query_ids"]),
            "receipt_utc": datetime.now(UTC).isoformat(),
            "issuer": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=("prepare", *PUBLIC))
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.path)
    else:
        issue(args.root, args.mode, args.path)
