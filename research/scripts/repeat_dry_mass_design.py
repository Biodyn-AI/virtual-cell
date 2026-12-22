"""Build separate early-only design matrices and acquisition-disjoint training folds for dry-mass forecasts."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_forecast import early_field, physical_weights, read_early
from scipy.stats import rankdata


def label_roles(frame, targets):
    if frame.track_id.duplicated().any() or targets.track_id.duplicated().any():
        raise ValueError("Duplicate physical cell assignment")
    roles = frame.set_index("track_id").role
    if (
        not set(targets.track_id) <= set(roles.index)
        or (roles.loc[targets.track_id] != "calibration").any()
    ):
        raise ValueError("A held or unregistered cell supplied a training outcome")
    values = (
        targets.set_index("track_id").mass_at_4h.reindex(frame.track_id).to_numpy(float)
    )
    valid = np.isfinite(values) & (values > 0)
    y = np.full(len(values), np.nan)
    y[valid] = np.log2(values[valid] / frame.mass4.to_numpy()[valid])
    return y


def balanced_reference(frame, indices, limit):
    if len(indices) <= limit:
        return np.asarray(indices)
    subset = frame.iloc[indices][["site", "acquisition", "track_id"]].copy()
    subset["position"] = indices
    subset["hash"] = [hashlib.sha256(s.encode()).digest() for s in subset.track_id]
    ordered = subset.sort_values("hash")
    ordered["turn"] = ordered.groupby(["site", "acquisition"]).cumcount()
    return ordered.sort_values(["turn", "hash"]).position.to_numpy()[:limit]


def select_mixture(y, oof, weights):
    if (
        oof.shape != (len(y), 3)
        or len(weights) != len(y)
        or not np.isfinite(np.r_[y, oof.ravel(), weights]).all()
        or min(weights) < 0
        or not np.isclose(sum(weights), 1)
    ):
        raise ValueError(
            "Missing or incorrectly weighted disjoint calibration predictions"
        )
    # The penalty has units of log2 change. In particular it cannot dominate by scaling
    # a high-noise or high-growth acquisition by its raw mass in picograms.
    choices = []
    penalty = 0.002 * np.sqrt(50 / max(50, len(y)))
    for a, b in product(range(11), repeat=2):
        if a + b > 10:
            continue
        w = np.array([a, b, 10 - a - b]) / 10
        loss = weights @ abs(oof @ w - y) + penalty * np.sum((w - 1 / 3) ** 2)
        choices.append((loss, tuple(w)))
    return np.array(min(choices)[1])


def design(frame):
    names = None
    kinetics = {}
    extra = {}
    full_parts = []
    shape_parts = []
    positions = []
    for unit, idx in frame.groupby(["site", "acquisition"], sort=True).indices.items():
        local = frame.iloc[idx].reset_index(drop=True)
        if len(local) < 3:
            raise ValueError(
                "Fewer than three early tracks in acquisition " + str(unit)
            )
        bank, features, fit = early_field(local)
        if names is None:
            names = list(bank)
            kinetics = {k: np.full(len(frame), np.nan) for k in names}
        if list(bank) != names:
            raise ValueError("Different native predictor set")
        for key in names:
            kinetics[key][idx] = bank[key]
        t, m = read_early(local)
        intervals = np.diff(m, axis=1) / np.diff(t, axis=1)
        w = physical_weights(local)
        first = (m[:, 2] - m[:, 0]) / (t[:, 2] - t[:, 0])
        last = (m[:, -1] - m[:, 2]) / (t[:, -1] - t[:, 2])
        group = [
            w @ first,
            w @ last,
            w @ (last - first),
            w @ m[:, -1],
            np.average(abs(last - first), weights=w),
        ]
        common = np.column_stack([np.full(len(idx), v) for v in group])
        relative = (rankdata(m[:, -1]) - 0.5) / len(m)
        shape = np.column_stack(
            [m[:, -1], relative, m - m[:, -1, None], np.diff(t), intervals, common]
        )
        shape_parts.append(shape)
        full_parts.append(np.column_stack([shape, features]))
        positions.extend(idx.tolist())
        extra["/".join(map(str, unit))] = fit
    order = np.argsort(positions)
    factors = pd.get_dummies(
        frame[
            [
                "site",
                "line",
                "agent_name",
                *(["background"] if "background" in frame else []),
            ]
        ]
        .fillna("unreported")
        .astype(str),
        dtype=float,
    )
    dose = pd.to_numeric(
        frame.get("dose_uM", pd.Series(np.nan, index=frame.index)), errors="coerce"
    ).to_numpy(float)
    concentration = np.column_stack(
        [np.log1p(np.where(np.isfinite(dose), dose, 0)), np.isfinite(dose)]
    )
    shape = np.column_stack(
        [np.vstack(shape_parts)[order], factors.to_numpy(), concentration]
    )
    full = np.column_stack(
        [np.vstack(full_parts)[order], factors.to_numpy(), concentration]
    )
    if not np.isfinite(full).all():
        raise ValueError("Nonfinite early mass or regression features")
    return kinetics, shape, full, extra


def source_rows(lab, folder, york_arm):
    early = pd.read_csv(
        folder / "early.csv", keep_default_na=False, float_precision="round_trip"
    )
    targets = pd.read_csv(folder / "calibration.csv", float_precision="round_trip")
    if lab == "York":
        early = early[early.arm.eq(york_arm)].reset_index(drop=True)
        if york_arm == "untreated" and (folder / "backgrounds.csv").exists():
            background = pd.read_csv(folder / "backgrounds.csv", keep_default_na=False)
            early = early.merge(
                background[["track_id", "background"]],
                on="track_id",
                how="left",
                validate="one_to_one",
            )
            if early.background.isna().any():
                raise ValueError("Missing original York vehicle metadata")
    if lab == "Harvard":
        early = early[early.role.eq("calibration")].reset_index(drop=True)
    if lab in ("York", "Harvard"):
        targets = targets[targets.track_id.isin(early.track_id)]
    if not set(early.role) <= {"calibration", "held", "test"}:
        raise ValueError("Unknown source role")
    early["label"] = label_roles(early, targets)
    early["agent_name"] = early.get("drug", early.arm)
    early["study"] = lab
    return early


def prepare(root, york, harvard, utah=None, chronological=False):
    root.mkdir(exist_ok=True, parents=True)
    arm = "untreated" if utah is not None else "treated"
    partner = ("Utah", utah) if utah is not None else ("Brno", root / "brno/tables")
    inputs = [
        source_rows(lab, folder, arm)
        for lab, folder in (partner, ("York", york), ("Harvard", harvard))
    ]
    frame = pd.concat(inputs, ignore_index=True)
    if frame.track_id.duplicated().any():
        raise ValueError("Physical cell crosses study assignments")
    source_role = frame.groupby(["site", "acquisition"]).role.nunique()
    if (source_role > 1).any():
        raise ValueError("A receiving culture straddles the training and held roles")
    if chronological:
        from repeat_dry_mass_chronological import attach_clocks, strict_features

        frame = attach_clocks(frame, {partner[0]: partner[1], "York": york})
        native, shape, full, audit = strict_features(frame)
    else:
        native, shape, full, audit = design(frame)
    t, m = read_early(frame)
    q = frame.role.ne("calibration").to_numpy()
    fit = frame.role.eq("calibration").to_numpy() & np.isfinite(frame.label.to_numpy())
    names = list(native)
    frame.to_csv(
        root / "model_rows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    np.savez_compressed(
        root / "features.npz",
        ids=frame.track_id.to_numpy(str),
        study=frame.study.to_numpy(str),
        acquisition=frame.acquisition.to_numpy(str),
        y=frame.label.to_numpy(),
        train=fit,
        test=q,
        full=full,
        shape=shape,
        native=np.column_stack([native[k] for k in names]),
        names=np.array(names),
        time=t,
        log_mass=m,
    )
    (root / "early_dynamics.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    print(frame.groupby(["study", "role"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("york", type=Path)
    p.add_argument("harvard", type=Path)
    p.add_argument("--utah", type=Path)
    p.add_argument("--chronological", action="store_true")
    a = p.parse_args()
    prepare(a.root, a.york, a.harvard, a.utah, a.chronological)
