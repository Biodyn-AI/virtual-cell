"""Issue growth-law inputs from a field's completed tracks at each physical decision."""

import numpy as np
import pandas as pd
from repeat_dry_mass import estimate_dynamics
from repeat_dry_mass_forecast import (
    apply_kinetics,
    physical_weights,
    read_early,
    shapes,
)

# Cell growth and velocity standard deviations have units log2 mass per hour.
# The readout standard deviation is in log2 mass. This fallback uses no peer's data.
FIXED = {
    "mean_velocity": 1 / 24,
    "persistence_hours": 2.0,
    "variance": [0.02**2, 0.04**2, 0.12**2],
}


def attach_clocks(frame, folders):
    early = frame.copy()
    for col in ("first_hours", "final_early_hours", "final_early_frame"):
        early[col] = np.nan
    for lab, folder in folders.items():
        subset = early.study.eq(lab)
        if lab == "Brno":
            early.loc[subset, "first_hours"] = (
                early.loc[subset, "origin_frame"].to_numpy(float) * 0.05
            )
            early.loc[subset, "final_early_hours"] = early.loc[
                subset, "first_hours"
            ].to_numpy(float) + early.loc[subset, "time4"].to_numpy(float)
            early.loc[subset, "final_early_frame"] = (
                early.loc[subset, "origin_frame"].to_numpy(float) + 40
            )
        elif lab in ("York", "Utah"):
            native = pd.read_csv(
                folder / "native_clocks.csv", float_precision="round_trip"
            )
            if native.track_id.duplicated().any():
                raise ValueError("Duplicate original frame metadata")
            clocks = native.set_index("track_id").reindex(early.loc[subset, "track_id"])
            if (
                clocks[
                    [
                        "first_frame",
                        "final_early_frame",
                        "first_hours",
                        "final_early_hours",
                    ]
                ]
                .isna()
                .any()
                .any()
            ):
                raise ValueError("Missing native decision clock")
            if not np.array_equal(
                early.loc[subset, "origin_frame"].to_numpy(),
                clocks.first_frame.to_numpy(),
            ):
                raise ValueError("Different cell entry frame")
            for c in ("first_hours", "final_early_hours", "final_early_frame"):
                early.loc[subset, c] = clocks[c].to_numpy()
            if (
                np.max(
                    abs(
                        clocks.final_early_hours.to_numpy()
                        - clocks.first_hours.to_numpy()
                        - early.loc[subset, "time4"].to_numpy()
                    )
                )
                > 1e-5
            ):
                raise ValueError("Field clock differs from track clock")
    if "field" not in early:
        early["field"] = early.well
    missing = early.field.fillna("").eq("")
    early.loc[missing, "field"] = early.loc[missing, "well"]
    early["lineage"] = early.field.astype(str) + "/" + early.lineage.astype(str)
    return early


def calibration(frame):
    t, m = read_early(frame)
    w = physical_weights(frame)
    fit = estimate_dynamics(t, m, w)
    first = (m[:, 2] - m[:, 0]) / (t[:, 2] - t[:, 0])
    last = (m[:, -1] - m[:, 2]) / (t[:, -1] - t[:, 2])
    stats = np.array(
        [w @ first, w @ last, w @ (last - first), w @ m[:, -1], w @ abs(last - first)]
    )
    return fit, stats, np.sort(np.median(m, axis=1))


def issue_group(frame, fit, summary, reference):
    t, m = read_early(frame)
    n = len(m)
    mean = np.full(n, fit["mean_velocity"])
    sorted_mass = np.median(m, axis=1)
    if len(reference):
        rank = (
            np.searchsorted(reference, sorted_mass, side="left")
            + np.searchsorted(reference, sorted_mass, side="right")
        ) / (2 * len(reference))
    else:
        rank = np.full(n, 0.5)
    native = shapes(t, m)
    growth = apply_kinetics(t, m, fit, mean)
    native["mass_rate/global_prior"] = growth
    native["mass_rate/local_prior"] = growth.copy()
    native["mass_rate/mean_velocity_only"] = mean * (4 - t[:, -1])
    for name, v in {
        "denoised_population_velocity": [0.0, 0.0, 1.0],
        "persistent_slope": [sum(fit["variance"][:2]), 0.0, fit["variance"][2]],
        "no_readout_noise": [*fit["variance"][:2], 1e-13],
    }.items():
        native["mass_rate/" + name] = apply_kinetics(t, m, {**fit, "variance": v}, mean)
    native["population/24h_doubling"] = (4 - t[:, -1]) / 24.0
    # Unknown entry clock is encoded separately. Group summaries use only the last
    # published state, while the focal cell retains its own full five observations.
    origin = frame.first_hours.to_numpy(float)
    clock = np.c_[
        np.nan_to_num(origin),
        np.isfinite(origin),
        np.nan_to_num(frame.final_early_hours.to_numpy(float)),
    ]
    shape = np.c_[
        m[:, -1],
        rank,
        m - m[:, -1, None],
        np.diff(t),
        np.diff(m) / np.diff(t),
        np.tile(summary, (n, 1)),
        clock,
    ]
    full = np.c_[shape, sorted_mass, mean, *native.values()]
    return native, shape, full


def strict_features(frame, factor_levels=None):
    f = frame.reset_index(drop=True)
    order = []
    shape = []
    full = []
    native = {}
    fallback = 0
    summary_by_field = {}
    for group, idx in f.groupby(
        ["study", "acquisition", "field"], sort=True
    ).indices.items():
        local = f.iloc[idx].reset_index(drop=True)
        end = local.final_early_hours.to_numpy(float)
        bucket = np.where(np.isfinite(end), np.floor(np.nan_to_num(end) / 6), -1)
        snapshots = []
        for k in sorted(set(bucket)):
            selected = np.flatnonzero(bucket == k)
            cutoff = float(np.min(end[selected])) if k >= 0 else None
            available = (
                np.flatnonzero(end <= cutoff)
                if cutoff is not None
                else np.array([], int)
            )
            fixed = len(available) < 3
            if fixed:
                fit = FIXED
                summary = np.array([1 / 24, 1 / 24, 0.0, 0.0, 0.0])
                reference = np.empty(0)
                fallback += len(selected)
            else:
                fit, summary, reference = calibration(local.iloc[available])
            current = local.iloc[selected]
            bank, short, long = issue_group(current, fit, summary, reference)
            for name, v in bank.items():
                native.setdefault(name, []).append(v)
            order.extend(idx[selected])
            shape.append(short)
            full.append(long)
            snapshots.append(
                {
                    "decision_cutoff_hours": cutoff,
                    "available_tracks": len(available),
                    "issued": len(selected),
                    "fixed_prior": fixed,
                    "fit": fit,
                }
            )
        summary_by_field["/".join(group)] = snapshots
    restore = np.argsort(order)
    categories = ["site", "line", "agent_name"] + (
        ["background"] if "background" in f else []
    )
    factors_by_name = f[categories].fillna("unreported").astype(str)
    if factor_levels is not None:
        for c in factors_by_name:
            factors_by_name[c] = pd.Categorical(
                factors_by_name[c], categories=factor_levels[c]
            )
    categorical = pd.get_dummies(factors_by_name, dtype=float).to_numpy()
    dose = pd.to_numeric(
        f.get("dose_uM", pd.Series(np.nan, index=f.index)), errors="coerce"
    ).to_numpy(float)
    factors = np.c_[
        categorical, np.log1p(np.where(np.isfinite(dose), dose, 0.0)), np.isfinite(dose)
    ]
    return (
        {n: np.concatenate(v)[restore] for n, v in native.items()},
        np.c_[np.vstack(shape)[restore], factors],
        np.c_[np.vstack(full)[restore], factors],
        {
            "tracks_using_fixed_prior": fallback,
            "fields": summary_by_field,
            "fixed_prior": FIXED,
        },
    )
