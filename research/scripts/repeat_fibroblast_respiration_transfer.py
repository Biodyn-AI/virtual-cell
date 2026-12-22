"""Transfer the single previously frozen respiratory predictor to a separate institution."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_dry_mass_provenance import snapshot
from repeat_dense_growth_independent import sign_sensitivity
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_fibroblast_respiration_fit import TASKS
from repeat_fibroblast_respiration_model import well_weights
from repeat_fibroblast_respiration_score import (
    COMPONENTS,
    NOMINEE,
    comparison,
    frozen_predictions,
    inputs,
    read_bank,
)


def seal(root, primary):
    joint = verify_joint(primary)
    record = json.loads((primary / "joint_seal.json").read_text())
    if tuple(record["components"]) != COMPONENTS or record["nominee"] != NOMINEE:
        raise ValueError("The original respiratory forecast was changed")
    t = root / "transfer"
    site = t / "Pittsburgh"
    ids, forecasts, _ = read_bank(t, "Pittsburgh", calibration=False)
    names, matrix = frozen_predictions(
        forecasts, np.array(record["single_weight_vector"])
    )
    with np.load(primary / record["forecast_banks_sha256"]["Columbia"][0]) as z:
        if names != z["names"].tolist():
            raise ValueError("The external comparator field differs")
    output = site / "issued_forecasts.npz"
    if not output.exists():
        np.savez_compressed(output, ids=ids, values=matrix, names=np.array(names))
    else:
        with np.load(output) as old:
            if (
                not np.array_equal(old["names"], names)
                or not np.array_equal(old["ids"], ids)
                or not np.array_equal(old["values"], matrix)
            ):
                raise ValueError("Existing external predictions differ")
    validation = root / "wave_concordance.json"
    corrected = root / "wave_concordance_corrected.json"
    original_passes = json.loads(validation.read_text())["passed_registered_tolerance"]
    review = json.loads(corrected.read_text())
    if review["original_reader_sha256"] != sha(validation):
        raise ValueError("Selected-view review refers to another original reader")
    passes = original_passes or (
        review["passed_registered_tolerance"]
        and review["pittsburgh_identical_references"]
    )
    deps = [
        root / "pittsburgh/registration.md",
        root / "pittsburgh/registration.json",
        root / "reader_validation_plan.md",
        root / "selected_view_validation_plan.md",
        root / "wave_saved_reference_changed_errors.json",
        root / "openreadout/release.json",
        t / "repro/score_transfer_models.py",
        site / "early.csv",
        site / "calibration.csv",
        site / "domain_fit_audit.json",
        *[
            t / "models" / ("Pittsburgh_" + task + ".npz")
            for task in ("features", "domain", *TASKS)
        ],
    ]
    deps.extend(
        snapshot(
            root,
            Path(__file__).parent,
            [
                "repeat_fibroblast_respiration_" + name + ".py"
                for name in (
                    "concordance",
                    "reference",
                    "pittsburgh",
                    "transfer",
                    "fit",
                    "domain",
                )
            ],
        )
    )
    for well_file, settings in review["pittsburgh"].items():
        if sha(root / "pittsburgh" / well_file) != settings["sha256"]:
            raise ValueError(
                "External physical acquisition differs from reference audit"
            )
    immutable(
        root / "pittsburgh_seal.json",
        {
            "nominee": NOMINEE,
            "primary_joint_sha256": joint,
            "single_weight_vector": record["single_weight_vector"],
            "bank_sha256": sha(output),
            "source_registry_sha256": sha(site / "source_registry.json"),
            "raw_concordance_sha256": sha(validation),
            "saved_reference_review_sha256": sha(corrected),
            "original_reader_passed": original_passes,
            "eligible_as_raw_replication": passes,
            "role": (
                "independent prediction" if passes else "raw-reconstruction sensitivity"
            ),
            "dependencies": {str(p.relative_to(root)): sha(p) for p in deps},
            "issued": len(ids),
            "methods": len(names),
        },
    )
    return sha(root / "pittsburgh_seal.json")


def score(root):
    t = root / "transfer"
    site = t / "Pittsburgh"
    sealfile = root / "pittsburgh_seal.json"
    record = json.loads(sealfile.read_text())
    receipt = json.loads((site / "truth.json").read_text())
    if (
        receipt["joint_sha256"] != sha(sealfile)
        or receipt["held_sha256"] != sha(site / "held.csv")
        or sha(site / "issued_forecasts.npz") != record["bank_sha256"]
    ):
        raise ValueError("Third-site physical or numeric receipt changed")
    with np.load(site / "issued_forecasts.npz") as z:
        ids = z["ids"]
        names = z["names"].tolist()
        values = z["values"]
    f = inputs(t, "Pittsburgh")
    cal = f[f.role.eq("calibration")]
    f = f[f.role.eq("held")].reset_index(drop=True)
    label = pd.read_csv(site / "held.csv", float_precision="round_trip").set_index(
        "well_id"
    )
    if set(label.index) != set(ids) or not np.array_equal(f.well_id, ids):
        raise ValueError("Changed external roster")
    truth = label.response.reindex(ids).to_numpy()
    seen = f.donor.isin(cal.donor).to_numpy()
    rep = replicate_reference(f, truth)
    both = np.isfinite(rep) & np.isfinite(truth)
    w = well_weights(f[both])
    output = {
        "role": record["role"],
        "joint_sha256": sha(sealfile),
        "issued": len(ids),
        "scored": int(np.isfinite(truth).sum()),
        "replicate_mae": float(w @ abs(rep[both] - truth[both])),
        "paired_replicates": int(both.sum()),
        "panels": {},
    }
    for panel, mask in {
        "all": np.ones(len(ids), bool),
        "seen_donor": seen,
        "unseen_donor": ~seen,
        **{"date/" + day: f.date.eq(day).to_numpy() for day in sorted(set(f.date))},
    }.items():
        ok = mask & np.isfinite(truth)
        if not ok.any():
            output["panels"][panel] = {"issued": int(mask.sum()), "scored": 0}
            continue
        point, dates, _ = comparison(
            f[ok],
            truth[ok],
            values[ok],
            names,
            NOMINEE,
            29073,
            draws=6000 if panel == "all" else 0,
        )
        if panel == "all":
            j = names.index(NOMINEE)
            rivals = [i for i in range(len(names)) if i != j]
            losses = dates.to_numpy()
            point["date_sign_test"] = sign_sensitivity(
                losses[:, rivals] - losses[:, j : j + 1], [names[i] for i in rivals]
            )
        output["panels"][panel] = point
    immutable(root / "pittsburgh_scores.json", output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    a = p.parse_args()
    if a.stage == "seal":
        print(seal(a.root, a.primary))
    else:
        print(score(a.root)["panels"]["all"]["point_margin"])
