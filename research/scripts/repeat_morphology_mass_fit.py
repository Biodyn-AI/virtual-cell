"""Issue all registered learners on the same enrollment and verified calibration dates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_models import booster, numerical
from repeat_morphology_mass_models import (
    balanced,
    features,
    fixed_controls,
    physical_growth,
    reference_rows,
)


def responses(frame, observed):
    allowed = frame.track_id[frame.role == "calibration"]
    if (
        observed.track_id.duplicated().any()
        or set(allowed) != set(observed.track_id)
        or frame.track_id.duplicated().any()
    ):
        raise ValueError("Calibration roster mismatch or held outcome supplied")
    mass = observed.set_index("track_id").mass8.reindex(frame.track_id).to_numpy(float)
    if np.isfinite(mass[mass <= 0]).any():
        raise ValueError("Nonpositive mass should be explicitly marked unobservable")
    return np.log2(mass / frame.mass4.to_numpy())


def read_projection(root):
    frame = pd.read_csv(root / "issued.csv", float_precision="round_trip")
    observed = pd.read_csv(
        root / "calibration_outcomes.csv", float_precision="round_trip"
    )
    y = responses(frame, observed)
    tr = np.flatnonzero(np.isfinite(y))
    qu = np.flatnonzero(frame.role.to_numpy() == "test")
    if len(set(frame.iloc[tr].date) & set(frame.iloc[qu].date)):
        raise ValueError("Calibration and receiving physical dates overlap")
    return frame, features(frame), y, tr, qu


def issue(task, frame, design, y, tr, qu, feature, weights):
    from sklearn.ensemble import HistGradientBoostingRegressor

    ref = reference_rows(frame, tr)
    w = balanced(frame.iloc[ref])
    anchor_mode = "full" if feature == "full" else "mass_only"
    p = physical_growth(design, ref, y[ref], np.r_[ref, qu], w, anchor_mode)
    base, finish = p[: len(ref)], p[len(ref) :]
    x, q = design[feature][ref], design[feature][qu]
    if task == "classical":
        field = numerical(x, y[ref], q, base, finish, w)
        if feature == "full":
            for mode in ("full", "mass_only", "no_motion", "no_area", "no_density"):
                field[f"physical/{mode}"] = physical_growth(
                    design, ref, y[ref], qu, w, mode
                )
            field.update(
                {f"fixed/{k}": v[qu] for k, v in fixed_controls(design).items()}
            )
    elif task == "hist_oof":
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=130, min_samples_leaf=18, random_state=426
        )
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(x, sample_weight=w)
        model.fit(scaler.transform(x), y[ref] - base, sample_weight=w * len(w))
        field = {
            "hist_abs/residual": model.predict(scaler.transform(q)) + finish,
            "physical/full": finish,
        }
    elif task == "boosted":
        field = booster(x, y[ref], q, base, finish, w)
    else:
        from repeat_turnover_sparse_predict import public

        field = {}
        # Direct and residual inputs, reference IDs, architecture and checkpoint are identical.
        for mode, labels, offset in (
            ("direct", y[ref], 0),
            ("residual", y[ref] - base, finish),
        ):
            outputs = public(x, labels, q, task, weights)
            field.update({f"{task}/{mode}/{k}": v + offset for k, v in outputs.items()})
    return {f"{feature}/{k}": np.clip(v, -6, 6) for k, v in field.items()}


def run(root, task, weights):
    frame, design, y, training, query = read_projection(root)
    bank, oof = {}, {}
    for view in ("full", "mass"):
        bank.update(issue(task, frame, design, y, training, query, view, weights))
    if task in ("classical", "boosted", "tabicl"):
        for date in sorted(set(frame.date.iloc[training])):
            fold = frame.date.iloc[training].to_numpy() == date
            forecasts = issue(
                "hist_oof" if task == "classical" else task,
                frame,
                design,
                y,
                training[~fold],
                training[fold],
                "full",
                weights,
            )
            for name, values in forecasts.items():
                oof.setdefault(name, np.full(len(training), np.nan))[fold] = values
    out = root / "parts"
    out.mkdir(exist_ok=True)
    names, oof_names = sorted(bank), sorted(oof)
    values = np.column_stack([bank[n] for n in names])
    heldout = (
        np.column_stack([oof[n] for n in oof_names])
        if oof
        else np.empty((len(training), 0))
    )
    if not np.isfinite(values).all() or not np.isfinite(heldout).all():
        raise ValueError("Unissued numerical cell prediction")
    with (out / f"{task}.part").open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=frame.track_id.to_numpy(str)[query],
            names=names,
            values=values,
            train_ids=frame.track_id.to_numpy(str)[training],
            oof_names=np.asarray(oof_names, dtype=str),
            oof=heldout,
        )
    (out / f"{task}.part").replace(out / f"{task}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "task",
        choices=[
            "classical",
            "boosted",
            "tabicl",
            "tabdpt",
            "kumo_small",
            "kumo_medium",
            "kumo_large",
        ],
    )
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    run(a.root, a.task, a.weights)
