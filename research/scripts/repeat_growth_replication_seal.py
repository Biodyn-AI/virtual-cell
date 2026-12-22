"""Seal the complete field on the two receiving laboratories before physical release."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_growth_replication import combine
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth_seal import KEYS, STAGES, sha, write_bank


def native_table(path, keys):
    f = pd.read_csv(
        path, float_precision="round_trip", dtype={k: str for k in KEYS[:-1]}
    )
    idx = list(KEYS)
    if f.duplicated(idx).any():
        raise ValueError("Duplicate native group")
    official = pd.DataFrame(keys).set_index(idx)
    f = f.set_index(idx)
    if not f.index.isin(official.index).all():
        raise ValueError("Unknown native physical group")
    vals = f.reindex(official.index)
    cols = [k for k in vals if k.startswith("phenopop/")]
    if not cols:
        raise ValueError("Missing published comparator")
    return {k: vals[k].to_numpy(float) for k in cols}


def stage_bank(root, ids, stages):
    methods = {}
    paths = []
    for stage in stages:
        p = root / "parts" / f"external_{stage}.npz"
        with np.load(p) as z:
            names = z["names"].tolist()
            values = z["values"]
            if (
                not np.array_equal(ids, z["ids"])
                or len(set(names)) != len(names)
                or set(methods) & set(names)
                or values.shape != (len(ids), len(names))
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Incomplete model or misaligned group in {p}")
            methods.update(zip(names, values.T, strict=True))
        paths.append(p)
    return methods, paths


def seal(root, source):
    selection = json.loads((root / "nomination.json").read_text())
    for name, value in selection["sha256"].items():
        if sha(root / name) != value:
            raise ValueError("Changed nomination input")
    early = sha(source / "early_nuclear_counts.csv")
    if early != (root / "revised/early_sha256.txt").read_text().strip():
        raise ValueError("Changed early panel")
    with np.load(root / "revised/features/external.npz") as z:
        if np.isfinite(z["y_query"]).any():
            raise ValueError("Unmasked input")
        ids = z["ids"]
        keys = {k: z[k] for k in KEYS}
    bank, paths = stage_bank(root / "revised", ids, STAGES)
    combine(bank)
    bank["public_three_medians"] = (
        bank["tabicl/direct/median"]
        + bank["tabdpt/direct/median"]
        + bank["kumo_large/median"]
    ) / 3
    bank["repeat_corrected_public_medians"] = (
        bank["tabicl/residual/median"]
        + bank["tabdpt/residual/median"]
        + bank["kumo_large/median"]
    ) / 3
    bank["mean_direct_public_and_prior"] = (
        bank["public_three_medians"] + bank["gate_peer"]
    ) / 2
    # Compare the real seven-acquisition historical predictors deployed in the previous trial.
    # These use the original features; enriched public methods above also see every new repeat feature.
    prior, other = stage_bank(root / "legacy", ids, ("native", "tabicl", "tabdpt"))
    prior["native_and_tabicl"] = (
        prior["vehicle_density_24.0"] + prior["tabicl/direct/median"]
    ) / 2
    bank.update({"original_archive/" + k: v for k, v in prior.items()})
    paths += other
    for name in ("forecasts.csv.gz", "joint_original.csv.gz"):
        p = root / "phenopop" / name
        extra = native_table(p, keys)
        if set(extra) & set(bank):
            raise ValueError("Duplicate native model name")
        bank.update(extra)
        paths.append(p)
    paths += [
        root / name
        for name in (
            "phenopop/coverage.json",
            "phenopop/revised_inputs.json",
            "phenopop/joint_original_coverage.json",
            "nomination.json",
            "frozen_plan.md",
            "revised/early_sha256.txt",
            "revised/features/external.npz",
            "legacy/features/external.npz",
            "development/ector_historical_physical.csv.gz",
            "development/ector_source_review.json",
            "model_provenance.json",
        )
    ]
    mask = keys["dose"] > 0
    full = {k: v[mask] for k, v in bank.items() if np.isfinite(v[mask]).all()}
    for name, models, take in [
        ("forecasts", full, mask),
        ("all_methods", {k: v[mask] for k, v in bank.items()}, mask),
        ("vehicle_forecasts", {k: v[~mask] for k, v in bank.items()}, ~mask),
    ]:
        path = root / (name + ".npz")
        write_bank(path, {k: v[take] for k, v in keys.items()}, models)
        paths.append(path)
    nominee = selection["nominee"]
    equivalent = {}
    for site in np.unique(keys["site"]):
        use = mask & (keys["site"] == site)
        equivalent[str(site)] = [
            k
            for k, v in bank.items()
            if k != nominee
            and np.isfinite(v[use]).all()
            and np.allclose(v[use], bank[nominee][use], rtol=0, atol=1e-12)
        ]
    payload = {
        "forecast": "forecasts.npz",
        "nominee": nominee,
        "early_sha256": early,
        "source_registry_sha256": sha(source / "frozen_source_registry.json"),
        "files": {str(p.relative_to(root)): sha(p) for p in paths},
        "equivalent_to_nominee_by_site": equivalent,
        "methods_full": len(full),
        "methods_total": len(bank),
        "groups_by_site": {
            str(s): int((mask & (keys["site"] == s)).sum())
            for s in np.unique(keys["site"])
        },
    }
    save_immutable(root / "f21_joint_numeric_seal.json", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    seal(a.root, a.source)
