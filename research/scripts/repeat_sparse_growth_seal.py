"""Nominate, seal and identify every two-observation forecast before joint release."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth_archive import FOLDS, nominate

STAGES = (
    "native",
    "numeric",
    "tabicl",
    "tabicl_all",
    "tabdpt",
    "boosted",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
    "chronos2",
    "chronos3",
)
KEYS = ("site", "plate", "line", "drug", "dose")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weighted_mae(loss, unit, drug):
    groups = []
    for u in np.unique(unit):
        this = unit == u
        groups.append(
            np.mean(
                [loss[this & (drug == k)].mean(0) for k in np.unique(drug[this])], 0
            )
        )
    return np.mean(groups, 0)


def blends(v):
    v["native_and_tabicl"] = (v["vehicle_density_24.0"] + v["tabicl/direct/median"]) / 2
    v["analog_and_residual_tabicl"] = (
        v["same_drug_archive"] + v["tabicl/residual/median"]
    ) / 2
    v["mixed_native_analog"] = (
        v["native_and_tabicl"] + v["analog_and_residual_tabicl"]
    ) / 2
    v["mixed_with_tabdpt"] = (v["mixed_native_analog"] + v["tabdpt/direct/median"]) / 2
    v["public_two_medians"] = (
        v["tabicl/direct/median"] + v["tabdpt/direct/median"]
    ) / 2


def audit_canonical(root):
    """Only compound-derived query inputs may change when reissuing external forecasts."""
    audit = {}
    for fold in (*FOLDS, "external"):
        a = root / "features" / f"{fold}.npz"
        b = root / "canonical" / "features" / f"{fold}.npz"
        with np.load(a) as old, np.load(b) as new:
            if set(old.files) != set(new.files):
                raise ValueError("Changed observable schema")
            changed = []
            for key in sorted(old.files):
                left, right = old[key], new[key]
                if not np.array_equal(left, right, equal_nan=left.dtype.kind in "fc"):
                    changed.append(key)
            if set(changed) - {"train", "query", "analog"}:
                raise ValueError(
                    f"Different early observable or outcome in {fold}: {changed}"
                )
        audit[fold] = {
            "changed_arrays": changed,
            "original_sha256": sha(a),
            "corrected_sha256": sha(b),
        }
    return audit


def feature_source(root, fold):
    return root / "canonical/features" / f"{fold}.npz"


def part_source(root, fold, stage):
    audit = json.loads((root / "canonical_identity_audit.json").read_text())
    # Sequence models use only the directly observed count histories, unchanged by drug aliases.
    reuse = stage in ("chronos2", "chronos3") or (
        fold != "external" and not audit[fold]["changed_arrays"]
    )
    directory = root / ("parts" if reuse else "canonical/parts")
    return directory / f"{fold}_{stage}.npz"


def bank(root, fold, full=False):
    stages = STAGES if full else ("native", "tabicl", "tabdpt")
    paths = [feature_source(root, fold)]
    with np.load(paths[0]) as z:
        ids = z["ids"]
        if fold == "external" and np.isfinite(z["y_query"]).any():
            raise ValueError("Held future in feature bank")
    est = {}
    for task in stages:
        f = part_source(root, fold, task)
        paths.append(f)
        with np.load(f) as bundle:
            names = bundle["names"].tolist()
            if (
                not np.array_equal(ids, bundle["ids"])
                or set(names) & set(est)
                or len(set(names)) != len(names)
                or bundle["values"].shape != (len(ids), len(names))
                or not np.isfinite(bundle["values"]).all()
            ):
                raise ValueError(f"Different or incomplete forecasts at {fold}/{task}")
            est.update(zip(names, bundle["values"].T))
    blends(est)
    if full:
        est["public_three_medians"] = (
            est["tabicl/direct/median"]
            + est["tabdpt/direct/median"]
            + est["kumo_large/median"]
        ) / 3
        # The very same input projection supports conventional, learned and no-mechanism rivals.
        est["public_ensemble_with_native_residual"] = (
            est["tabicl/residual/median"]
            + est["tabdpt/residual/median"]
            + est["kumo_large/median"]
        ) / 3
    return ids, est, paths


def select(root):
    errors = {}
    checks = {}
    for fold in FOLDS:
        _, est, paths = bank(root, fold)
        checks.update({str(f.relative_to(root)): sha(f) for f in paths})
        with np.load(feature_source(root, fold)) as z:
            permitted = np.isfinite(z["y_query"]) & (z["dose"] > 0)
            by = {}
            for lab in np.unique(z["site"][permitted]):
                take = permitted & (z["site"] == lab)
                loss = np.abs(
                    np.stack(list(est.values()), 1)[take] - z["y_query"][take, None]
                )
                units = np.array(
                    [
                        plate + "/" + line
                        for plate, line in zip(
                            z["plate"][take], z["line"][take], strict=True
                        )
                    ]
                )
                scores = weighted_mae(loss, units, z["drug"][take])
                by[str(lab)] = dict(zip(est, scores.tolist()))
            errors[fold] = by
    name, ratios = nominate(errors)
    save_immutable(
        root / "nomination.json",
        {
            "selected": name,
            "institution_ratios": ratios,
            "development_errors": errors,
            "sha256": checks,
        },
    )
    return name


def native(root, features, suffix=""):
    src = root / ("phenopop" + ("_" + suffix if suffix else "") + "_forecasts.csv.gz")
    report = root / "phenopop" / suffix / "coverage.json"
    f = pd.read_csv(
        src, dtype={k: str for k in KEYS[:-1]}, float_precision="round_trip"
    )
    if f.duplicated(list(KEYS)).any():
        raise ValueError("Repeated native forecast key")
    roster = pd.DataFrame({k: features[k] for k in KEYS})
    indexed = f.set_index(list(KEYS))
    if not indexed.index.isin(roster.set_index(list(KEYS)).index).all():
        raise ValueError("Native comparator introduced different groups")
    out = indexed.reindex(roster.set_index(list(KEYS)).index)
    if not report.is_file():
        raise ValueError("Missing native coverage")
    return {
        str(k): pd.to_numeric(out[k], errors="raise").to_numpy(float) for k in out
    }, [src, report]


def write_bank(path, keys, models):
    names = np.array(list(models))
    v = np.stack(list(models.values()))
    if path.exists():
        with np.load(path) as old:
            if (
                not np.array_equal(old["names"], names)
                or not np.array_equal(old["values"], v, equal_nan=True)
                or any(not np.array_equal(old[k], arr) for k, arr in keys.items())
            ):
                raise ValueError("Frozen groups or estimates changed")
        return
    scratch = path.with_suffix(".partial.npz")
    np.savez_compressed(scratch, names=names, values=v, **keys)
    scratch.rename(path)


def seal(root, source):
    selection = json.loads((root / "nomination.json").read_text())
    for name, value in selection["sha256"].items():
        if sha(root / name) != value:
            raise ValueError("Development changed")
    _, nums, paths = bank(root, "external", True)
    with np.load(feature_source(root, "external")) as z:
        keys = {k: z[k] for k in KEYS}
        for suffix in ("", "native32", "native200"):
            pub, other = native(root, keys, suffix)
            if set(pub) & set(nums):
                raise ValueError("Native model label conflict")
            nums.update(pub)
            paths += other
    mask = keys["dose"] > 0
    complete = {k: v[mask] for k, v in nums.items() if np.isfinite(v[mask]).all()}
    all_est = {k: v[mask] for k, v in nums.items()}
    for name, pred, take in [
        ("forecasts", complete, mask),
        ("all_methods", all_est, mask),
        ("vehicle_forecasts", {k: v[~mask] for k, v in nums.items()}, ~mask),
    ]:
        path = root / (name + ".npz")
        write_bank(path, {k: v[take] for k, v in keys.items()}, pred)
        paths.append(path)
    paths += [
        root / name
        for name in (
            "nomination.json",
            "group_inputs.json",
            "development.csv.gz",
            "receiving.csv.gz",
            "frozen_plan.md",
            "evaluation_plan.md",
            "canonical_identity_audit.json",
            "phenopop/plan.md",
            "phenopop/identifiability.json",
            "phenopop/structural_diagnostics.json",
        )
    ]
    early = sha(source / "early_nuclear_counts.csv")
    if early != json.loads((root / "group_inputs.json").read_text())["early_sha256"]:
        raise ValueError("Changed source projection")
    seal = {
        "early_sha256": early,
        "source_registry_sha256": sha(source / "frozen_source_registry.json"),
        "nominee": selection["selected"],
        "forecast": "forecasts.npz",
        "files": {str(p.relative_to(root)): sha(p) for p in paths},
        "methods_full": len(complete),
        "methods_total": len(all_est),
        "groups_by_site": {
            str(s): int((keys["site"][mask] == s).sum())
            for s in np.unique(keys["site"])
        },
    }
    save_immutable(root / "f20_joint_numeric_seal.json", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=("nominate", "seal", "audit"))
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.task == "audit":
        save_immutable(
            a.root / "canonical_identity_audit.json", audit_canonical(a.root)
        )
    elif a.task == "nominate":
        print(select(a.root))
    else:
        seal(a.root, a.source)
