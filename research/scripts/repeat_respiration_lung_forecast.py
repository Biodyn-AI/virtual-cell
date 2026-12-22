"""Transfer the conditional respiration model to two USC lung fibroblast lines."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from repeat_dry_mass_models import numerical, booster
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_fibroblast_respiration_fit import TASKS, median_groups
from repeat_fibroblast_respiration_model import design, native_forecast, well_weights
from repeat_fibroblast_respiration_score import (
    comparison,
    frozen_predictions,
    inputs,
    NOMINEE,
    read_bank,
)
from repeat_turnover_sparse_predict import public

LOCAL_NOMINEE = "classical/native/kinetic/donor_condition"


def earlier_culture(frame, y, tr, query):
    known = frame.iloc[tr].copy()
    known["response"] = y[tr]
    local = known[known.lab.eq("USC")]
    q = frame.iloc[query]
    if set(local.date) & set(q.date) or not np.isfinite(local.response).all():
        raise ValueError("An evaluation date entered earlier controls")
    # Give each previous biological culture equal weight, however many technical wells it had.
    cultures = local.groupby(
        ["donor", "condition", "culture"], sort=True
    ).response.median()
    result = {}
    for name, keys in [
        ("same_culture", ["donor", "condition", "culture"]),
        ("same_line_condition", ["donor", "condition"]),
    ]:
        mapping = cultures.groupby(level=keys).median()
        result[name] = mapping.reindex(pd.MultiIndex.from_frame(q[keys])).to_numpy()
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("No matching earlier USC culture")
    return result


def local_comparators(root, task, weight):
    f = inputs(root, "USC")
    ex, groups = design(f)
    with np.load(root / "models/USC_features.npz") as z:
        tr = np.flatnonzero(z["train"])
        q = np.flatnonzero(z["test"])
        y = z["y"]
        ids = z["ids"]
    if np.isfinite(y[q]).any() or set(f.date.iloc[tr]) & set(f.date.iloc[q]):
        raise ValueError("A held measurement entered the historical predictors")
    w = well_weights(f.iloc[tr])
    # The standalone physiology and direct, unencoded public and tabular alternatives can all
    # run with one previous acquisition. Identity features are the ordinary source metadata.
    measured = ex.to_numpy(float)
    whole = np.c_[
        measured,
        pd.get_dummies(f[["donor", "condition", "culture"]], dtype=float).to_numpy(),
    ]
    forecasts = {}
    if task == "classical":
        native, _, _ = native_forecast(f, ex, groups, y, tr, q)
        forecasts.update({"native/" + k: v for k, v in native.items()})
        forecasts.update(earlier_culture(f, y, tr, q))
    for label, field in [("with_identity", whole), ("without_identity", measured)]:
        gx, keys, _ = median_groups(field[tr], groups[tr])
        gq, _, expand = median_groups(field[q], groups[q])
        gy, yk, _ = median_groups(y[tr, None], groups[tr])
        if not np.array_equal(keys, yk):
            raise ValueError("Different calibration cultures")
        for unit, x, target, query, weights in [
            ("well", field[tr], y[tr], field[q], w),
            ("culture", gx, gy[:, 0], gq, np.ones(len(keys)) / len(keys)),
        ]:
            # Basal OCR is available at prediction time and is a common residual anchor.
            baseline = x[:, ex.columns.get_loc("basal")]
            end = query[:, ex.columns.get_loc("basal")]
            if task in ("classical", "boosted"):
                estimates = (numerical if task == "classical" else booster)(
                    x, target, query, baseline, end, weights
                )
            else:
                estimates = {
                    "direct/" + k: v
                    for k, v in public(x, target, query, task, weight).items()
                }
                estimates.update(
                    {
                        "residual/" + k: v + end
                        for k, v in public(
                            x, target - baseline, query, task, weight
                        ).items()
                    }
                )
            for k, v in estimates.items():
                forecasts["/".join([label, unit, k])] = (
                    v if unit == "well" else v[expand]
                )
    names = sorted(forecasts)
    values = np.column_stack([forecasts[n] for n in names])
    if not np.isfinite(values).all():
        raise ValueError("A designated estimate is missing")
    np.savez_compressed(
        root / "models" / ("USC_" + task + ".npz"),
        ids=ids[q],
        names=np.array(names),
        values=values,
    )


def seal(root, primary):
    joint = verify_joint(primary)
    parent = json.loads((primary / "joint_seal.json").read_text())
    weights = np.array(parent["single_weight_vector"])
    banks = {}
    deps = [
        root / "registration.md",
        root / "metadata_addendum.md",
        root / "source_receipt.json",
        root / "repro/score_models.py",
        root / "repro/acquire.py",
    ]
    for arm in ("local", "augmented"):
        run = root / arm
        ids, pred, _ = read_bank(run, "USC", calibration=False)
        if arm == "augmented":
            f = inputs(run, "USC")
            with np.load(run / "models/USC_features.npz") as z:
                additional = earlier_culture(
                    f, z["y"], np.flatnonzero(z["train"]), np.flatnonzero(z["test"])
                )
            pred.update({"USC_previous/" + k: v for k, v in additional.items()})
            names, values = frozen_predictions(pred, weights)
        else:
            names = sorted(pred)
            values = np.column_stack([pred[n] for n in names])
        if not np.isfinite(values).all() or len(set(names)) != len(names):
            raise ValueError("Incomplete external comparison")
        out = run / "USC/issued.npz"
        np.savez_compressed(out, names=np.array(names), ids=ids, values=values)
        banks[str(out.relative_to(root))] = sha(out)
        deps.extend(
            run / "USC" / n
            for n in (
                "early.csv",
                "calibration.csv",
                "calibration_cycles.csv",
                "domain_native_fits.csv",
                "domain_fit_audit.json",
            )
        )
        deps.extend(
            run / "models" / ("USC_" + n + ".npz")
            for n in ("features", "domain", *TASKS)
        )
    from repeat_dry_mass_provenance import snapshot

    deps.extend(
        snapshot(
            root,
            Path(__file__).parent,
            [
                "repeat_respiration_lung_forecast.py",
                "repeat_respiration_lung_fibroblast.py",
                "repeat_fibroblast_respiration_fit.py",
                "repeat_fibroblast_respiration_domain.py",
            ],
        )
    )
    immutable(
        root / "usc_seal.json",
        dict(
            parent_joint_sha256=joint,
            weights=weights.tolist(),
            banks=banks,
            local_registry_sha256=sha(root / "local/USC/source_registry.json"),
            local_original_nominee_available=False,
            reason="one calibration date for whole-date exclusion",
            dependencies_sha256={str(p.relative_to(root)): sha(p) for p in deps},
        ),
    )


def score(root):
    path = root / "usc_seal.json"
    receipt = json.loads(path.read_text())
    held = root / "local/USC/held.csv"
    truth_record = json.loads((held.parent / "truth.json").read_text())
    if truth_record != {"joint_sha256": sha(path), "held_sha256": sha(held)}:
        raise ValueError("Changed USC physical outcome")
    labels = pd.read_csv(held, float_precision="round_trip").set_index("well_id")
    f = inputs(root / "local", "USC")
    f = f[f.role.eq("held")].reset_index(drop=True)
    if labels.index.duplicated().any() or set(labels.index) != set(f.well_id):
        raise ValueError("Different well register")
    y = labels.response.reindex(f.well_id).to_numpy()
    physical = replicate_reference(f, y)
    output = {}
    for arm, nominee in [("local", LOCAL_NOMINEE), ("augmented", NOMINEE)]:
        bank = root / arm / "USC/issued.npz"
        if sha(bank) != receipt["banks"][str(bank.relative_to(root))]:
            raise ValueError("Changed predictions")
        with np.load(bank) as z:
            if not np.array_equal(z["ids"], f.well_id):
                raise ValueError("Well order differs")
            names = z["names"].tolist()
            v = z["values"]
        panels = {
            "all": np.ones(len(f), bool),
            "reference_condition": f.condition.eq("U6").to_numpy(),
        }
        for name, ix in f.groupby("donor").indices.items():
            panels[name] = f.index.isin(ix)
        for (line, arm_name), ix in f.groupby(["donor", "condition"]).indices.items():
            panels[line + "/" + arm_name] = f.index.isin(ix)
        out = {}
        for tag, included in panels.items():
            ok = included & np.isfinite(y)
            rows = f[ok]
            points, _, _ = comparison(rows, y[ok], v[ok], names, nominee, 42, draws=0)
            rep = ok & np.isfinite(physical)
            points["matched_measured_well_reference_mae"] = (
                float(well_weights(f[rep]) @ abs(y[rep] - physical[rep]))
                if rep.any()
                else None
            )
            points["issued"] = int(sum(included))
            points["independent_dates"] = rows.date.nunique()
            points["sampling_uncertainty"] = (
                "one held acquisition; between-date uncertainty unidentifiable"
            )
            by_culture = pd.DataFrame(
                {
                    "culture": rows.culture,
                    "absolute_error": abs(v[ok, names.index(nominee)] - y[ok]),
                }
            )
            points["technical_error_by_culture"] = (
                by_culture.groupby("culture")
                .absolute_error.agg(["mean", "min", "max", "count"])
                .to_dict("index")
            )
            out[tag] = points
        output[arm] = out
    immutable(
        root / "scores.json",
        dict(physical_truth_sha256=sha(held), joint_sha256=sha(path), panels=output),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.root, a.primary)
    else:
        score(a.root)
