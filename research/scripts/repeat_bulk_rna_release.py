"""Seal the complete equal-input forecast field for the two external bulk RNA studies."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_public import save_bank
from repeat_erk_pulse_source import digest
from repeat_kumo_regression import CHECKPOINTS

SCOPES = ("Boston", "Utrecht", "pooled", "donor_average")
WEIGHTS = {
    "tabicl": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
    "tabdpt": "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb",
    **{"kumo_" + size: value for size, value in CHECKPOINTS.items()},
}
NOMINEE = "donor_average/both/rank/fractional/equal_blend"
REGISTRATION = "4abae7bf9e1a05001734e4306beba345193133599864f70b0e251461882feaf9"


def summaries(engine):
    if engine not in WEIGHTS:
        raise ValueError("Unregistered model")
    return ("median", "quantile_average") if engine.startswith("kumo_") else ("mean", "median")


def accelerator_paths(bank, engine):
    """Keep the original CPU pilot and the matching accelerator validation together."""
    variant = str(bank.get("execution_variant", "windowed"))
    if variant == "windowed":
        return engine + ".json", "accelerator_parts"
    if variant == "streaming":
        return engine + "_streaming.json", "streaming_parts"
    raise ValueError("Unregistered execution backend")


def supervised_roster(kind):
    learners = {
        "conventional": ("linear", "ridge", "nearest", "extra_trees", "forest",
                         "hist_absolute_error", "hist_squared_error", "equal_blend"),
        "boosted": ("catboost", "lightgbm", "xgboost"),
    }[kind]
    names = {"/".join(parts) for parts in product(
        SCOPES, ("neither", "train_only", "query_only", "both"), ("rank", "absolute"),
        ("additive", "direct", "fractional"), learners)}
    return names | {s + "/constant_donor_median" for s in SCOPES}


def append_bank(merged, ids, take, bank, expected, allow_duplicates=()):
    """Identify each row by its physical ID and reject conflicting reissues."""
    names, values = bank["names"], bank["values"]
    if (len(names) != len(expected) or set(names) != expected or
            not np.array_equal(bank["ids"], ids[take]) or
            values.shape != (take.sum(), len(names)) or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError("Unregistered method, misaligned row, or invalid fraction")
    for name, column in zip(names, values.T, strict=True):
        target = merged.setdefault(name, np.full(len(ids), np.nan))
        if np.any(np.isfinite(target[take])):
            if name not in allow_duplicates or not np.array_equal(target[take], column):
                raise ValueError("Duplicate or conflicting predictions")
        else:
            target[take] = column


def seal(root):
    def read_bank(path):
        receipts[str(path.relative_to(root))] = digest(path)
        with np.load(path) as bank:
            return dict(bank)

    if digest(root / "registration.json") != REGISTRATION:
        raise ValueError("Original registration differs")
    registry = json.loads((root / "packet.json").read_text())
    packet_sha = digest(root / "packet.json")
    receipts = {}
    train, query = (read_bank(root / "inputs" / (tag + ".npz")) for tag in ("train", "query"))
    if (receipts["inputs/train.npz"] != registry["train"]
            or receipts["inputs/query.npz"] != registry["query"]
            or registry["registered"] != REGISTRATION):
        raise ValueError("Source inputs differ from the frozen packet")

    primary = query["primary"]
    ids, folds = query["ids"][primary], query["fold"][primary]
    common = (root / "inputs/common_genes.txt").read_text().splitlines()
    expected_ids = [s + "/" + g for s in ("Melbourne", "SanDiego") for g in common]
    if len(common) != len(set(common)) or len(common) != 3557 or list(ids) != expected_ids:
        raise ValueError("Wrong laboratory or registered gene universe")
    merged = {}
    physical = read_bank(root / "parts/physical.npz")
    if len(physical["names"]) != 66 or receipts["parts/physical.npz"] != registry["physical"]:
        raise ValueError("Incomplete physical roster")
    append_bank(merged, ids, np.ones(len(ids), bool), physical, set(physical["names"]))
    for fold in range(4):
        take = folds == fold
        for kind in ("conventional", "boosted"):
            bank = read_bank(root / "parts" / f"{kind}_{fold}.npz")
            append_bank(merged, ids, take, bank, supervised_roster(kind),
                        {s + "/constant_donor_median" for s in SCOPES})
        for engine, weight in WEIGHTS.items():
            for mode in ("direct", "additive"):
                for source in SCOPES[:3]:
                    part = root / "public_parts" / engine / f"{source}_{mode}_{fold}.npz"
                    bank = read_bank(part)
                    if "backend" in bank:
                        proof_name, accelerator_folder = accelerator_paths(bank, engine)
                        proof_path = root / "verified_accelerators" / proof_name
                        proof = json.loads(proof_path.read_text())
                        pilot = "Boston_direct_0.npz"
                        if (not proof["passed"] or proof["weight"] != weight or proof["packet"] != packet_sha
                                or proof["cpu"] != digest(root / "public_parts" / engine / pilot)
                                or proof["accelerator"] != digest(root / accelerator_folder / engine / pilot)
                                or str(bank["backend"]) != proof["backend"]
                                or str(bank["parity_gate"]) != proof["historical_gate"]):
                            raise ValueError("Unverified public-model execution backend")
                        receipts[str(proof_path.relative_to(root))] = digest(proof_path)
                    train_mask = train["fold"] != fold
                    if source != "pooled":
                        train_mask &= train["site"] == source
                    if (str(bank["packet"]) != packet_sha or str(bank["weight"]) != weight
                            or not np.array_equal(bank["train_ids"], train["ids"][train_mask])
                            or set(train["genes"][train_mask]) & set(query["genes"][primary][take])):
                        raise ValueError("Public estimator used a different checkpoint or training set")
                    names = {f"{source}/public/{engine}/{mode}/{k}" for k in summaries(engine)}
                    append_bank(merged, ids, take, bank, names)
    for engine in WEIGHTS:
        for mode, summary in product(("direct", "additive"), summaries(engine)):
            key = f"/public/{engine}/{mode}/{summary}"
            merged["donor_average" + key] = (merged["Boston" + key] + merged["Utrecht" + key]) / 2
    if len(merged) != 1206 or NOMINEE not in merged or any(not np.isfinite(v).all() for v in merged.values()):
        raise ValueError("Incomplete designated comparison")
    result = root / "all_forecasts.npz"
    save_bank(result, ids, merged, packet=packet_sha, registration=REGISTRATION)
    immutable(root / "forecast_seal.json", {"registration": REGISTRATION, "packet": packet_sha,
              "forecasts": digest(result), "inputs_and_banks": receipts, "methods": len(merged),
              "site_gene_pairs": len(ids), "nominee": NOMINEE, "release_code": digest(Path(__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    seal(cli.parse_args().root)
