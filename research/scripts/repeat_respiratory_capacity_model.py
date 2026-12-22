"""Forecast uncoupled oxygen flux using basal respiration, leak and shared culture effects."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, nnls
from repeat_fibroblast_respiration_model import design, pooled_offset, prepare


def capacity_physics(frame, ex, y, train, query):
    if set(frame.date.iloc[train]) & set(frame.date.iloc[query]):
        raise ValueError("A physical date entered both sides of the forecast")
    keys = ["date", "plate", "donor", "culture"]
    obs = frame.iloc[train][keys].reset_index(drop=True).copy()
    obs["target"] = np.asarray(y)[train]
    if not np.isfinite(obs.target).all():
        raise ValueError("Nonfinite historical capacity")
    for term in ("center", "leak_center", "deviation", "leak_deviation"):
        obs[term] = ex[term].to_numpy()[train]
    grouped = obs.groupby(keys, sort=True).median().reset_index()
    # The group-level calibration objective gives each acquisition equal influence.
    w = 1 / grouped.groupby("date", sort=True).date.transform("size").to_numpy()
    y0 = grouped.target.to_numpy()
    within = (
        obs.target.to_numpy()
        - obs.groupby(keys, sort=False).target.transform("median").to_numpy()
    )
    predictions = {}
    for label, centers, devs in (
        ("two_phase", ["center", "leak_center"], ["deviation", "leak_deviation"]),
        ("basal_only", ["center"], ["deviation"]),
        ("leak_only", ["leak_center"], ["leak_deviation"]),
    ):
        x = np.column_stack([np.ones(len(grouped)), grouped[centers].to_numpy()])
        weights = w.copy()
        for _ in range(4):
            root_w = np.sqrt(weights)
            coef = lsq_linear(
                x * root_w[:, None],
                y0 * root_w,
                bounds=([-np.inf] + [0] * len(centers), np.inf),
            ).x
            residual = y0 - x @ coef
            scale = max(
                1e-8, 1.4826 * np.median(np.abs(residual - np.median(residual)))
            )
            weights = w * np.minimum(
                1, 1.345 * scale / np.maximum(np.abs(residual), 1e-12)
            )
        target = ex.iloc[query]
        mean = coef[0] + target[centers].to_numpy() @ coef[1:]
        donor = pooled_offset(frame.donor.iloc[query], grouped.donor, y0 - x @ coef)
        # Within-group variation estimates a distinct well effect; only calibration targets enter the fit.
        dx = obs[devs].to_numpy()
        if np.any(dx):
            slopes = nnls(
                np.vstack([dx, np.eye(len(devs)) * 1e-4]),
                np.r_[within, np.zeros(len(devs))],
            )[0]
        else:
            slopes = np.zeros(len(devs))
        adjust = target[devs].to_numpy() @ slopes
        predictions[label] = mean + donor + adjust
        if label == "two_phase":
            predictions["without_donor"] = mean + adjust
            predictions["without_well"] = mean + donor
    return predictions


def prepare_capacity(root, site):
    src = root / site
    base = root / "models"
    base.mkdir(exist_ok=True)
    reduced = root / "basal_only"
    sub = reduced / site
    sub.mkdir(parents=True, exist_ok=True)
    # This separate feature store supplies the exact basal-only ablation to the same public estimators.
    for name in ("early.csv", "calibration.csv"):
        dest = sub / name
        if not dest.exists():
            dest.symlink_to((src / name).resolve())
    f, original, group, y, tr, te = prepare(reduced, site)
    alternate = f.copy()
    for i in range(3):
        alternate["basal" + str(i)] = f["leak" + str(i)]
    leak, groups = design(alternate)
    if not np.array_equal(groups, group):
        raise ValueError("Physical phase groups differ")
    # Shared position and elapsed-day features already occur in the basal representation.
    leak = leak.drop(
        columns=["plate_row", "plate_column", "edge", "acquisition_days"]
    ).add_prefix("leak_")
    extra = leak.copy()
    extra["coupled_flux"] = original.basal - leak.leak_basal
    extra["coupled_group"] = original.center - leak.leak_center
    with np.load(reduced / "models" / (site + "_features.npz")) as z:
        fields = {k: z[k] for k in z.files}
    fields.update(
        names=np.array([*original.columns, *extra.columns], str),
        early=np.c_[original.to_numpy(float), extra.to_numpy(float)],
        full=np.c_[fields["full"], extra.to_numpy(float)],
        no_identity=np.c_[fields["no_identity"], extra.to_numpy(float)],
    )
    np.savez_compressed(base / (site + "_features.npz"), **fields)
    ex = pd.concat([original, extra], axis=1)
    train = np.flatnonzero(tr)
    test = np.flatnonzero(te)
    pred = capacity_physics(f, ex, y, train, test)
    folds = np.array_split(np.array(sorted(set(f.date.iloc[train]))), 4)
    cross = np.full(len(train), np.nan)
    for days in folds:
        keep = f.date.iloc[train].isin(days).to_numpy()
        cross[keep] = capacity_physics(f, ex, y, train[~keep], train[keep])["two_phase"]
    if not np.isfinite(cross).all():
        raise ValueError("Unissued historical capacity forecast")
    names = sorted(pred)
    np.savez_compressed(
        base / (site + "_physiology.npz"),
        ids=f.well_id.to_numpy(str)[test],
        names=np.array(names),
        values=np.column_stack([pred[k] for k in names]),
        train_ids=f.well_id.to_numpy(str)[train],
        oof_names=np.array(["two_phase"]),
        oof=cross[:, None],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("Munich", "Columbia"))
    a = p.parse_args()
    prepare_capacity(a.root, a.site)
