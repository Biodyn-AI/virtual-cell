"""Freeze both external capacity panels and evaluate the same method in each lab."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_capacity_lab_transfer import CAPACITY, SITES, verify_transfer
from repeat_capacity_residual import combined, NOMINEE, PUBLIC
from repeat_dry_mass_provenance import snapshot
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_fibroblast_respiration_fit import TASKS
from repeat_fibroblast_respiration_model import well_weights
from repeat_fibroblast_respiration_score import comparison, inputs
from repeat_respiratory_capacity_prior import predict_prior
from repeat_respiratory_capacity_score import combine


ALPHA = 0.05 / (39 * 40)


def read_columns(path, ids, prefix):
    with np.load(path) as bank:
        if not np.array_equal(bank["ids"], ids):
            raise ValueError(f"Different physical well on {path}")
        values = bank["values"]
        names = bank["names"].tolist()
    if (
        len(set(names)) != len(names)
        or values.shape != (len(ids), len(names))
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid forecast columns on {path}")
    return {prefix + "/" + k: v for k, v in zip(names, values.T, strict=True)}


def issue(root):
    if (root / "joint_seal.json").exists():
        return verify_transfer(root)
    parent = root.parent / CAPACITY
    original = verify_joint(parent)
    weights = np.array(
        json.loads((parent / "joint_seal.json").read_text())["single_weight_vector"]
    )
    frame = inputs(root, "Pooled").query("role == 'held'").reset_index(drop=True)
    ids = frame.well_id.to_numpy(str)
    full, basal, corrections = {}, {}, {}
    dependencies = [
        root / "registered_plan.md",
        root / "repro/run.py",
        root / "repro/repeat_fibroblast_respiration_domain.R",
    ]
    for folder, methods, bank in [
        (root, (*TASKS, "domain", "physiology"), full),
        (root / "basal_only", TASKS, basal),
    ]:
        dependencies.append(folder / "models/Pooled_features.npz")
        for task in methods:
            path = folder / "models" / ("Pooled_" + task + ".npz")
            columns = read_columns(path, ids, task)
            # The original inhibition-ratio prior predicts the preceding phase. Supply the capacity priors below.
            bank.update(
                {k: v for k, v in columns.items() if "ocrbayes" not in k.casefold()}
            )
            dependencies.append(path)
    full.update(
        {"domain/OCRbayes_capacity/" + k: v for k, v in predict_prior(frame).items()}
    )
    methods = combine(full, basal, weights)
    for task in PUBLIC:
        path = root / "residual" / ("Pooled_" + task + ".npz")
        corrections.update(read_columns(path, ids, task))
        dependencies.append(path)
    extra = combined(corrections, full["physiology/two_phase"])
    for name, value in extra.items():
        methods[name if name == NOMINEE else "matched/" + name] = value
    names = sorted(methods)
    values = np.column_stack([methods[k] for k in names])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete external prediction")
    dependencies += [
        root / "residual/Pooled_features.npz",
        root / "residual/Pooled_source.json",
    ]
    dependencies += [
        root / site / "source_registry.json" for site in ("Pooled", *SITES)
    ]
    dependencies += [root / site / "early.csv" for site in ("Pooled", *SITES)]
    dependencies += [
        root / "Pooled" / n
        for n in ("calibration.csv", "domain_native_fits.csv", "domain_fit_audit.json")
    ]
    dependencies += snapshot(
        root, Path(__file__).parent, ["repeat_capacity_lab_transfer_score.py"]
    )
    banks = {}
    for site in SITES:
        mask = frame.lab.eq(site).to_numpy()
        if not np.array_equal(ids[mask], inputs(root, site).well_id):
            raise ValueError("Different receiving site roster")
        output = root / site / "issued.npz"
        if output.exists():
            with np.load(output) as old:
                for k, v in (
                    ("ids", ids[mask]),
                    ("values", values[mask]),
                    ("names", names),
                ):
                    np.testing.assert_array_equal(old[k], v)
        else:
            np.savez_compressed(
                output, ids=ids[mask], names=np.array(names), values=values[mask]
            )
        banks[site] = sha(output)
    immutable(
        root / "joint_seal.json",
        {
            "family": 39,
            "nominee": NOMINEE,
            "alpha": ALPHA,
            "original_capacity_seal": original,
            "family31_weights": weights.tolist(),
            "banks": banks,
            "files": {
                str(p.relative_to(root)): sha(p) for p in sorted(set(dependencies))
            },
        },
    )
    return verify_transfer(root)


def score(root):
    joint = verify_transfer(root)
    output = {"joint_sha256": joint, "unit": "pmol oxygen/minute/well", "sites": {}}
    for i, site in enumerate(SITES):
        prefix = inputs(root, site)
        held = root / site / "held.csv"
        if json.loads((held.parent / "truth.json").read_text()) != {
            "joint_sha256": joint,
            "held_sha256": sha(held),
        }:
            raise ValueError("Changed receiving measurements")
        measured = pd.read_csv(held, float_precision="round_trip").set_index("well_id")
        if measured.index.duplicated().any() or set(measured.index) != set(
            prefix.well_id
        ):
            raise ValueError("Changed receiving measurement roster")
        y = measured.response.reindex(prefix.well_id).to_numpy()
        with np.load(root / site / "issued.npz") as bank:
            np.testing.assert_array_equal(bank["ids"], prefix.well_id)
            methods, values = bank["names"].tolist(), bank["values"]
        primary = ~prefix.challenge_evidence.eq("conflicting_reagent").to_numpy()
        groups = {"supported": primary, "all_issued": np.ones(len(prefix), bool)}
        for col in ("date", "donor", "challenge_evidence"):
            for label in sorted(prefix[col].unique()):
                group = prefix[col].eq(label).to_numpy()
                groups[col + "/" + label] = (
                    group if col == "challenge_evidence" else primary & group
                )
                if col == "date":
                    groups["omit_date/" + label] = primary & ~group
        panels = {}
        for k, mask in groups.items():
            visible = mask & np.isfinite(y)
            panels[k] = {"issued": int(mask.sum()), "measured": int(visible.sum())}
            if not visible.any():
                continue

            def evaluate(draws):
                return comparison(
                    prefix[visible],
                    y[visible],
                    values[visible],
                    methods,
                    NOMINEE,
                    39033 + i,
                    draws=draws,
                    alpha=ALPHA,
                )[0]

            statistics = evaluate(6000 if k == "supported" else 0)
            if k == "supported":
                if statistics["point_margin"] > 0:
                    statistics = evaluate(100000)
                paired = replicate_reference(prefix[visible], y[visible])
                complete = np.isfinite(paired)
                panels[k]["repeat_wells"] = int(complete.sum())
                if complete.any():
                    panels[k]["repeat_mae"] = float(
                        well_weights(prefix[visible][complete])
                        @ abs(paired[complete] - y[visible][complete])
                    )
                panels[k]["minimum_one_sided_date_sign_p"] = 2.0 ** (
                    -statistics["dates"]
                )
            panels[k]["comparison"] = statistics
        output["sites"][site] = panels
    immutable(root / "scores.json", output)
    return output
