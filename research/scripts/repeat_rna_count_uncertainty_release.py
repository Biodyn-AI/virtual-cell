"""Verify every registered assay-specific RNA competitor before opening either test set."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_rna_splicing_release import ENGINES, seal, score_banks
from repeat_rna_count_uncertainty import KINDS, NOMINEE


def expected(kind):
    if kind == "measurement":
        return {
            f"measurement/{pool}_{k}_{mode}"
            for pool in ("mature", "both")
            for k in (1, 2, 4)
            for mode in ("ordinary", "corrected")
        }
    if kind in ("conventional", "boosted"):
        trees = (
            ("extra_trees", "forest", "hist_absolute_error", "hist_squared_error")
            if kind == "conventional"
            else ("catboost", "lightgbm", "xgboost")
        )
        learners = (
            (*trees, "nearest", "ridge", "linear") if kind == "conventional" else trees
        )
        return {
            f"{bank}/{mode}/{n}"
            for bank, l in (("depth_weighted", trees), ("site", learners))
            for n in l
            for mode in ("direct", "one_pool_residual")
        }
    if kind not in KINDS:
        raise ValueError("Unknown public regressor")
    return {
        f"site_public/{kind}/{m}/{a}"
        for a in ("median", "quantile_average" if kind.startswith("kumo_") else "mean")
        for m in ("direct", "residual")
    }


def seal_pair(root, parent):
    seal(parent)
    with np.load(parent / "inputs/physical_packet.npz") as packet:
        ids = packet["query_ids"]
    reg = json.loads((root / "registration.json").read_text())
    if (
        reg["plan"] != digest(root / "registered_plan.md")
        or reg["parent_inputs"] != digest(parent / "packet_registry.json")
        or reg["parent_outcomes_opened"]
    ):
        raise ValueError("Different receiving cohort or registration")
    receipts = {}
    for kind in KINDS:
        f = root / "parts" / (kind + ".npz")
        cert = f.with_suffix(".json")
        meta = json.loads(cert.read_text())
        if (
            digest(f) != meta["bank"]
            or meta["parent_input"] != reg["parent_inputs"]
            or meta["family56_plan"] != reg["plan"]
        ):
            raise ValueError("Different issued RNA forecasts")
        with np.load(f) as z:
            names = z["names"]
            v = z["values"]
            if (
                not np.array_equal(ids, z["ids"])
                or sorted(names) != sorted(expected(kind))
                or v.shape != (len(ids), len(names))
                or not ((v >= 0) & (v <= 1)).all()
            ):
                raise ValueError("An assay-specific RNA forecast is missing or invalid")
        receipts[kind] = {
            "bank": meta["bank"],
            "receipt": digest(cert),
            "names": sorted(names),
        }
    stamp = parent / "forecast_seal.json"
    n = json.loads(stamp.read_text())["methods"]
    immutable(
        root / "joint_forecast_seal.json",
        {
            "nominee": NOMINEE,
            "registration": digest(root / "registration.json"),
            "parent_seal": digest(stamp),
            "methods": n + sum(len(v["names"]) for v in receipts.values()),
            "queries": len(ids),
            "banks": receipts,
        },
    )


def score(root, parent, annotation):
    seal_pair(root, parent)
    stamp = root / "joint_forecast_seal.json"
    for site in ("Utrecht", "Boston"):
        with np.load(parent / "held" / (site + ".npz")) as z:
            if str(z["joint_seal"]) != digest(stamp):
                raise ValueError("Target measurements precede these joint predictions")
    paths = [parent / "parts" / (k + ".npz") for k in ENGINES] + [
        root / "parts" / (k + ".npz") for k in KINDS
    ]
    score_banks(parent, annotation, paths, root, stamp, NOMINEE, 0.05 / (56 * 57))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("annotation", nargs="?", type=Path)
    args = cli.parse_args()
    if args.stage == "seal":
        seal_pair(args.root, args.parent)
    else:
        score(args.root, args.parent, args.annotation)
