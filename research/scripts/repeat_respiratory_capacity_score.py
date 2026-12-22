"""Freeze and evaluate the two-stage capacity predictor in two independent laboratories."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_respiratory_capacity_prior import predict_prior
from repeat_dry_mass_provenance import snapshot
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_fibroblast_respiration_fit import TASKS
from repeat_fibroblast_respiration_model import SITES, weights, well_weights
from repeat_fibroblast_respiration_score import comparison, inputs

ALPHA = 0.05 / (31 * 32)
NOMINEE = "virtual_cell/uncoupler_capacity"
ABLATION = "ablation/without_oligomycin_readings"
COMPONENTS = (
    "physiology/two_phase",
    "tabicl/full/sample/direct/median/well_adjusted",
    "kumo_large/full/well/direct/median",
)


def combine(full, reduced, mixture):
    all_methods = {**full, **{"basal_only/" + k: v for k, v in reduced.items()}}
    all_methods[NOMINEE] = np.column_stack([full[k] for k in COMPONENTS]) @ mixture
    all_methods[ABLATION] = (
        np.column_stack(
            [
                full["physiology/basal_only"],
                reduced[COMPONENTS[1]],
                reduced[COMPONENTS[2]],
            ]
        )
        @ mixture
    )
    all_methods["ablation/without_physiology"] = np.column_stack(
        [full[k] for k in COMPONENTS[1:]]
    ).mean(1)
    return all_methods


def banks(root, site):
    f = inputs(root, site)
    pred = {}
    reduced = {}
    cross = {}
    used = []
    with np.load(root / "models" / (site + "_features.npz")) as z:
        tr, te = z["train"], z["test"]
        y = z["y"][tr]
        ids = z["ids"][te]
        train_ids = z["ids"][tr]
        if not np.array_equal(f.well_id, z["ids"]) or np.isfinite(z["y"][te]).any():
            raise ValueError("Invalid six-reading roster")
    for folder, dest, tasks in (
        (root, pred, (*TASKS, "domain", "physiology")),
        (root / "basal_only", reduced, TASKS),
    ):
        used.append(folder / "models" / (site + "_features.npz"))
        for task in tasks:
            path = folder / "models" / (site + "_" + task + ".npz")
            used.append(path)
            with np.load(path) as z:
                if not np.array_equal(ids, z["ids"]):
                    raise ValueError("Unequal physical receiving wells")
                for name, v in zip(z["names"], z["values"].T, strict=True):
                    # The published .357 ratio estimates ATP-inhibited respiration and has no capacity interpretation.
                    if "ocrbayes" not in name.lower():
                        dest[task + "/" + name] = v
                if folder == root and "oof_names" in z:
                    if not np.array_equal(z["train_ids"], train_ids):
                        raise ValueError("Calibration wells differ")
                    for name, v in zip(z["oof_names"], z["oof"].T, strict=True):
                        cross[task + "/" + name] = v
    if site == "Columbia":
        pred.update(
            {
                "domain/OCRbayes_capacity/" + k: v
                for k, v in predict_prior(f[te]).items()
            }
        )
    weight = well_weights(f[tr])
    ref = float(weight @ abs(cross["classical/native/fraction/individual"] - y))
    return (
        ids,
        pred,
        reduced,
        (np.column_stack([cross[k] for k in COMPONENTS]), y, weight, ref),
        used,
    )


def issue(root):
    if (root / "joint_seal.json").exists():
        return verify_joint(root)
    fields = {site: banks(root, site) for site in SITES}
    mixture = weights([fields[s][3] for s in SITES])
    registry = {}
    digests = {}
    cal = {}
    code = Path(__file__).parent
    used = snapshot(
        root,
        code,
        ["repeat_respiratory_capacity_" + n + ".py" for n in ("data", "model", "score")]
        + ["repeat_fibroblast_respiration_" + n + ".py" for n in ("fit", "domain")],
    )
    used += [
        root / "registered_plan.md",
        root / "ocrbayes_comparison_plan.md",
        *(root / "repro").glob("*.py"),
        *(root / "repro").glob("*.R"),
    ]
    previous = root.parent / "2026-12-07-repeat-fibroblast-respiration"
    prior = verify_joint(previous)
    for site, (ids, full, reduced, panel, paths) in fields.items():
        all_methods = combine(full, reduced, mixture)
        names = sorted(all_methods)
        values = np.column_stack([all_methods[k] for k in names])
        if not np.isfinite(values).all():
            raise ValueError("Missing complete competitor forecast")
        path = root / site / "issued_forecasts.npz"
        if path.exists():
            with np.load(path) as z:
                if not all(
                    np.array_equal(z[k], v)
                    for k, v in (("ids", ids), ("names", names), ("values", values))
                ):
                    raise ValueError("Different numerical field already issued")
        else:
            np.savez_compressed(path, ids=ids, names=np.array(names), values=values)
        registry[site] = sha(root / site / "source_registry.json")
        digests[site] = [str(path.relative_to(root)), sha(path)]
        used += paths + [
            root / site / key
            for key in (
                "source_registry.json",
                "early.csv",
                "calibration.csv",
                "domain_native_fits.csv",
                "domain_fit_audit.json",
            )
        ]
        o, y, w, ref = panel
        cal[site] = {
            "dates": int(
                inputs(root, site).query("role=='calibration'").date.nunique()
            ),
            "wells": len(y),
            "candidate_mae": float(w @ abs(o @ mixture - y)),
            "fraction_reference_mae": ref,
        }
    hashes = {str(p.relative_to(root)): sha(p) for p in set(used)}
    immutable(
        root / "model_provenance.json",
        {
            "local_sha256": hashes,
            "previous_joint_sha256": prior,
            "shared_original_programs_and_weights": sha(
                previous / "model_provenance.json"
            ),
        },
    )
    immutable(
        root / "joint_seal.json",
        {
            "family": 31,
            "family_alpha": ALPHA,
            "nominee": NOMINEE,
            "components": COMPONENTS,
            "single_weight_vector": mixture.tolist(),
            "calibration": cal,
            "source_registry_sha256": registry,
            "forecast_banks_sha256": digests,
            "provenance_sha256": sha(root / "model_provenance.json"),
        },
    )
    return verify_joint(root)


def score(root):
    token = verify_joint(root)
    out = {"joint_sha256": token, "metric": "pmol O2/min/well MAE", "sites": {}}
    for i, site in enumerate(SITES):
        folder = root / site
        proof = json.loads((folder / "truth.json").read_text())
        if proof["joint_sha256"] != token or proof["held_sha256"] != sha(
            folder / "held.csv"
        ):
            raise ValueError("Changed original capacity release")
        f = inputs(root, site)
        prior = set(f.loc[f.role.eq("calibration"), "donor"])
        f = f[f.role.eq("held")].reset_index(drop=True)
        measured = pd.read_csv(
            folder / "held.csv", float_precision="round_trip"
        ).set_index("well_id")
        if measured.index.duplicated().any() or set(measured.index) != set(f.well_id):
            raise ValueError("Different original capacity roster")
        measured = measured.reindex(f.well_id)
        with np.load(folder / "issued_forecasts.npz") as z:
            if not np.array_equal(z["ids"], f.well_id):
                raise ValueError("Different physical forecast order")
            names = z["names"].tolist()
            v = z["values"]
        primary = ~f.challenge_evidence.eq("conflicting_reagent").to_numpy()
        masks = {
            "all_supported": primary,
            "new_donor": primary & ~f.donor.isin(prior).to_numpy(),
            "seen_donor": primary & f.donor.isin(prior).to_numpy(),
        }
        masks.update(
            {
                "evidence/" + k: f.challenge_evidence.eq(k).to_numpy()
                for k in sorted(f.challenge_evidence.unique())
            }
        )
        masks.update(
            {
                "date/" + day: primary & f.date.eq(day).to_numpy()
                for day in sorted(f.date.unique())
            }
        )
        truth = measured.response.to_numpy()
        peak = measured.peak.to_numpy()
        panels = {}
        for tag, mask in masks.items():
            local = mask & np.isfinite(truth)
            entry = {"issued": int(mask.sum()), "measured": int(local.sum())}
            if local.any():
                draws = 6000 if tag == "all_supported" else 0
                point, _, _ = comparison(
                    f[local],
                    truth[local],
                    v[local],
                    names,
                    NOMINEE,
                    31001 + i,
                    draws=draws,
                    alpha=ALPHA,
                )
                if draws and point["point_margin"] > 0:
                    point, _, _ = comparison(
                        f[local],
                        truth[local],
                        v[local],
                        names,
                        NOMINEE,
                        31001 + i,
                        draws=100000,
                        alpha=ALPHA,
                    )
                entry["median"] = point
                if tag == "all_supported":
                    entry["peak_using_same_forecasts"] = comparison(
                        f[local],
                        peak[local],
                        v[local],
                        names,
                        NOMINEE,
                        31011 + i,
                        draws=6000,
                        alpha=ALPHA,
                    )[0]
                    local_frame = f[local]
                    target = truth[local]
                    paired = replicate_reference(local_frame, target)
                    ok = np.isfinite(paired)
                    entry["paired_repeat_wells"] = int(ok.sum())
                    if ok.any():
                        entry["replicate_mae"] = float(
                            well_weights(local_frame[ok]) @ abs(target[ok] - paired[ok])
                        )
                    entry["change_from_basal_mae"] = point["mae"][NOMINEE]
            panels[tag] = entry
        out["sites"][site] = panels
    out["positive_adjusted_in_both"] = all(
        min(
            d["margin_family_lower"]
            for d in v["all_supported"]["median"]["uncertainty"].values()
        )
        > 0
        for v in out["sites"].values()
    )
    immutable(root / "scores.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    a = p.parse_args()
    print(
        (
            issue(a.root)
            if a.stage == "seal"
            else score(a.root)["positive_adjusted_in_both"]
        ),
        flush=True,
    )
