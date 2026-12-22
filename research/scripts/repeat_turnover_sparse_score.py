"""Seal and score sparse protein turnover with exact source and calibration roles."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_turnover_sparse_predict import calibration_weights

SITES = ("madrid", "bcell", "monocyte")
ROSTERS = ("primary", "expanded")
STAGES = (
    "native",
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
    "historical",
)
NOMINEE = "sparse/calibrated_mixture"
TAIL = 0.05 / (24 * 25)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("An existing sparse release differs")
    if not path.exists():
        path.write_text(text)


def folder_for(root, roster):
    return root if roster == "primary" else root / "site_specific"


def collect(root, site, roster):
    path = root / "models"
    tag = site + "_" + roster
    src = folder_for(root, roster)
    deps = [
        src / f"{site}_local.npz",
        src / f"{site}_local.json",
        src / f"{site}_blind.npz",
        path / (tag + "_features.npz"),
        path / (tag + "_review.json"),
    ]
    with np.load(deps[0]) as z:
        role = z["anchor"]
        ids = np.char.upper(z["gene"][~role])
        source_ids = z["ids"][~role]
        if np.isfinite(z["late_cal"][~role]).any() or len(set(ids)) != len(ids):
            raise ValueError("Held identity or label collision")
    with np.load(path / (tag + "_features.npz")) as z:
        if (
            not np.array_equal(z["source_ids"], source_ids)
            or not np.array_equal(z["ids"], ids)
            or set(ids) & set(z["train_gene"])
        ):
            raise ValueError("Incorrect prospective gene assignment")
        y = z["train_y"]
        sparse = z["sparse_train"]
    bank = {}
    oof = {}
    for task in STAGES:
        file = path / f"{tag}_{task}.npz"
        deps.append(file)
        with np.load(file) as z:
            names = z["names"].tolist()
            v = z["values"]
            if (
                not np.array_equal(z["ids"], ids)
                or set(names) & set(bank)
                or len(set(names)) != len(names)
                or v.shape != (len(ids), len(names))
                or not np.isfinite(v).all()
            ):
                raise ValueError(f"Different or incomplete sparse bank: {tag}/{task}")
            bank.update(zip(names, v.T))
            if task in ("classical", "tabicl", "kumo_large"):
                oof[task] = z["oof"]
    components = np.stack(
        [
            bank["reliable/all_cal_offset"],
            bank["tabicl/direct/median"],
            bank["kumo_large/residual/median"],
        ]
    )
    o = np.column_stack([oof[k] for k in ("classical", "tabicl", "kumo_large")])
    weights = calibration_weights(o, y, sparse)
    canonical = [
        "reliable/all_cal_offset",
        "tabicl/direct/median",
        "kumo_large/residual/median",
    ]
    bank[NOMINEE] = weights @ components
    bank["sparse/equal_mixture"] = components.mean(0)
    bank["sparse/no_reliability"] = weights @ np.stack(
        [
            bank["raw/all_cal_offset"],
            bank["no_reliability/tabicl"],
            bank["no_reliability/kumo_large"],
        ]
    )
    bank["sparse/public_pair"] = components[1:].mean(0)
    bank["sparse/public_three"] = np.stack(
        [bank[k + "/direct/median"] for k in ("tabicl", "tabdpt", "kumo_large")]
    ).mean(0)
    # A pure empirical selector is another deployable rival with the same out-of-gene record.
    selected = int(np.argmin(np.mean(abs(o - y[:, None]), axis=0)))
    bank["sparse/selected_component"] = components[selected]
    return (
        ids,
        source_ids,
        bank,
        deps,
        {
            "weights": dict(zip(canonical, map(float, weights))),
            "calibration_genes": len(y),
            "sparse_calibrators": int(sparse.sum()),
            "best_calibration_component": canonical[selected],
        },
    )


def seal(root):
    paths = [
        root / "early_release.json",
        root / "frozen_model_plan.md",
        root / "model_provenance.json",
    ]
    for key in ("dalian", "munich", "swiss", "dundee"):
        paths += [
            root / "history" / f"{key}_early_peptides.npz",
            root / "history" / f"{key}_early_peptides.json",
        ]
    manifest = json.loads((root / "model_provenance.json").read_text())
    for name, h in manifest["frozen_local_files"].items():
        if sha(root / name) != h:
            raise ValueError("Changed sparse model dependency")
        paths.append(root / name)
    early = json.loads((root / "early_release.json").read_text())
    for name, h in early["sha256"].items():
        if sha(root / name) != h:
            raise ValueError("Changed early source dependency")
        paths.append(root / name)
    for name, h in manifest["external_files_relative_to_analyses"].items():
        if sha(root.parent / name) != h:
            raise ValueError("Changed historical or public model dependency")
    panels = {}
    for s in SITES:
        for roster in ROSTERS:
            ids, source_ids, bank, dep, selection = collect(root, s, roster)
            tag = s + "_" + roster
            names = sorted(bank)
            package = root / "models" / (tag + "_sealed.npz")
            payload = {
                "ids": ids,
                "source_ids": source_ids,
                "names": np.array(names),
                "values": np.stack([bank[k] for k in names], axis=1),
            }
            if package.exists():
                with np.load(package) as z:
                    if any(not np.array_equal(z[k], v) for k, v in payload.items()):
                        raise ValueError("Differing sealed forecasts")
            else:
                np.savez_compressed(package, **payload)
            paths.extend([*dep, package])
            panels[tag] = {"groups": len(ids), "methods": len(names), **selection}
    write(
        root / "release.json",
        {
            "nominee": NOMINEE,
            "panels": panels,
            "sha256": {str(p.relative_to(root)): sha(p) for p in paths},
        },
    )


def validate_registry(record):
    required = {"early_release.json", "frozen_model_plan.md", "model_provenance.json"}
    for study in ("dalian", "munich", "swiss", "dundee"):
        required.update(
            f"history/{study}_early_peptides.{ext}" for ext in ("json", "npz")
        )
    for site in SITES:
        required.add(f"source/{site}_early_peptides.npz")
        for roster in ROSTERS:
            prefix = "" if roster == "primary" else "site_specific/"
            required.update(
                prefix + site + suffix
                for suffix in ("_local.npz", "_local.json", "_blind.npz")
            )
            tag = f"models/{site}_{roster}_"
            required.add(tag + "review.json")
            required.update(
                tag + stage + ".npz" for stage in (*STAGES, "features", "sealed")
            )
    missing = required.difference(record["sha256"])
    if missing:
        raise ValueError(f"Sparse seal omits {sorted(missing)}")


def verify_release(root):
    record = json.loads((root / "release.json").read_text())
    if record["nominee"] != NOMINEE or set(record["panels"]) != {
        s + "_" + r for s in SITES for r in ROSTERS
    }:
        raise ValueError("Incomplete joint sparse release")
    validate_registry(record)
    for p, h in record["sha256"].items():
        if sha(root / p) != h:
            raise ValueError("Changed sparse dependency: " + p)
    for s in SITES:
        for r in ROSTERS:
            tag = s + "_" + r
            with np.load(root / "models" / (tag + "_sealed.npz")) as z:
                if (
                    z["values"].shape
                    != (
                        record["panels"][tag]["groups"],
                        record["panels"][tag]["methods"],
                    )
                    or NOMINEE not in z["names"]
                    or not np.isfinite(z["values"]).all()
                ):
                    raise ValueError("Incomplete sparse prediction bank")
    return record


def score(root, timed, draws=6000):
    from repeat_turnover_timed_score import assess

    record = verify_release(root)
    annotations = json.loads((timed / "complexes.json").read_text())
    panels = {}
    for s in SITES:
        for r in ROSTERS:
            tag = s + "_" + r
            source = folder_for(root, r)
            with (
                np.load(source / f"{s}_local.npz") as early,
                np.load(source / f"{s}_truth.npz") as truth,
                np.load(root / "models" / (tag + "_sealed.npz")) as z,
            ):
                keep = ~early["anchor"]
                if not np.array_equal(early["ids"], truth["ids"]) or not np.array_equal(
                    early["ids"][keep], z["source_ids"]
                ):
                    raise ValueError(
                        "Late physical source identity differs from forecast"
                    )
                obs = truth["late"][keep]
                ids = z["ids"]
                names = z["names"].tolist()
                est = z["values"]
                stratum = early["stratum"][keep]
                physical = early["physical"]
                global_genes = early["globally_disjoint"][keep]
            selection = record["panels"][tag]
            site = {}
            masks = {
                "all": np.ones(len(ids), bool),
                "one_pair": stratum == "one_pair",
                "envelope_only": stratum == "envelope_only",
            }
            if r == "expanded":
                masks["only_additional_site_genes"] = ~global_genes
            for key, mask in masks.items():
                sample = obs[mask]
                values = est[mask]
                measured = np.isfinite(sample).any(1)
                if measured.sum() >= 4:
                    report = assess(
                        names,
                        values,
                        sample,
                        ids[mask],
                        annotations,
                        NOMINEE,
                        draws,
                        TAIL,
                    )
                    if (
                        min(v["lower"] for v in report["uncertainty"].values()) > 0
                        and draws < 60000
                    ):
                        report = assess(
                            names,
                            values,
                            sample,
                            ids[mask],
                            annotations,
                            NOMINEE,
                            60000,
                            TAIL,
                        )
                else:
                    report = {
                        "issued": int(mask.sum()),
                        "scored": int(measured.sum()),
                        "reason": "Fewer than four measurable proteins",
                    }
                    if measured.any():
                        y = np.nanmean(sample[measured], axis=1)
                        mae = np.mean(abs(values[measured] - y[:, None]), axis=0)
                        report["descriptive_mae"] = dict(zip(names, map(float, mae)))
                report["per_series"] = {}
                for j, series in enumerate(physical):
                    good = np.isfinite(sample[:, j])
                    if good.any():
                        report["per_series"][str(series)] = {
                            "measured": int(good.sum()),
                            "mae": dict(
                                zip(
                                    names,
                                    np.mean(
                                        abs(values[good] - sample[good, j, None]),
                                        axis=0,
                                    ).tolist(),
                                )
                            ),
                        }
                common = (
                    np.flatnonzero(np.isfinite(sample).any(0))
                    if len(sample)
                    else np.array([])
                )
                if len(common) == 2:
                    v = sample[:, common]
                    ok = np.isfinite(v).all(1)
                    if ok.any():
                        report["physical_reference"] = {
                            "genes": int(ok.sum()),
                            "repeat_difference": float(
                                np.mean(abs(v[ok, 0] - v[ok, 1]))
                            ),
                            "candidate_to_physical": float(
                                np.mean(
                                    abs(values[ok, names.index(NOMINEE), None] - v[ok])
                                )
                            ),
                        }
                site[key] = report
            panels[tag] = {"selection": selection, "assays": site}
    write(
        root / "scores.json",
        {"nominee": NOMINEE, "family_tail": TAIL, "panels": panels},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["seal", "verify", "score"])
    p.add_argument("--timed", type=Path)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.root)
    elif a.stage == "verify":
        verify_release(a.root)
    else:
        score(a.root, a.timed)
