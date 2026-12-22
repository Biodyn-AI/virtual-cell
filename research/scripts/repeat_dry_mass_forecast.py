"""Issue a two-hour cell dry-mass forecast from five physical measurements and separate local calibrators."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass import conditional_change, estimate_dynamics, integrated_covariance
from scipy.stats import rankdata


def physical_weights(tracks):
    """Split mass equally among acquisition, well, identifiable lineage and its cell tracks."""
    keys = ["acquisition", "well", "lineage"]
    if not len(tracks) or tracks[keys].isna().any().any():
        raise ValueError("Missing physical hierarchy")
    weights = np.full(len(tracks), 1 / tracks.acquisition.nunique())
    for i, k in enumerate(keys[1:], start=1):
        weights /= (
            tracks.groupby(keys[:i], sort=False)[k].transform("nunique").to_numpy()
        )
    return (
        weights / tracks.groupby(keys, sort=False).lineage.transform("size").to_numpy()
    )


def read_early(tracks):
    if any(
        "future" in k.lower() or k in ("duration", "division_time", "mass_at_4h")
        for k in tracks
    ):
        raise ValueError("Early tracks contain a future-derived variable")
    times = tracks[[f"time{i}" for i in range(5)]].to_numpy(float)
    masses = tracks[[f"mass{i}" for i in range(5)]].to_numpy(float)
    if (
        not np.isfinite(times).all()
        or not np.isfinite(masses).all()
        or (masses <= 0).any()
        or (np.diff(times, axis=1) <= 0).any()
        or (times[:, -1] >= 4).any()
    ):
        raise ValueError("Invalid native early clock or measured dry mass")
    return times, np.log2(masses)


def shapes(times, log_mass):
    t = np.asarray(times, float)
    m = np.asarray(log_mass, float)
    means = t.mean(1)
    centered = t - means[:, None]
    denom = (centered**2).sum(1)
    calc = lambda a: (centered * a).sum(1) / denom
    horizon = 4 - t[:, -1]
    linear = np.exp2(m)
    ds = (m[:, -1] - m[:, 0]) / (t[:, -1] - t[:, 0])
    slope = calc(m)
    pairs = np.column_stack(
        [
            (m[:, j] - m[:, i]) / (t[:, j] - t[:, i])
            for i, j in combinations(range(5), 2)
        ]
    )
    robust = np.median(pairs, axis=1)
    return {
        "no_change": np.zeros(len(t)),
        "history/median": np.median(m, axis=1) - m[:, -1],
        "history/log_ols": m.mean(1) + (4 - means) * slope - m[:, -1],
        "history/log_slope_from_last": slope * horizon,
        "history/linear_mass_ols": np.log2(
            np.maximum(1e-6, linear.mean(1) + (4 - means) * calc(linear))
        )
        - m[:, -1],
        "history/endpoints": ds * horizon,
        "history/last_interval": (m[:, -1] - m[:, -2])
        / (t[:, -1] - t[:, -2])
        * horizon,
        "history/theil_sen": np.median(m - robust[:, None] * t, axis=1)
        + 4 * robust
        - m[:, -1],
    }


def irregular_kinetics(times, mass, fit, mu):
    """Solve the same readout-conditioned growth equations for distinct native clocks in batches."""
    variance = fit["variance"]
    output = np.empty(len(times))
    for start in range(0, len(times), 2048):
        batch = slice(start, start + 2048)
        early = times[batch]
        clocks = np.column_stack([early, np.full(len(early), 4.0)]) - early[:, :1]
        dt = np.diff(clocks, axis=1)
        cov = variance[0] * clocks[:, :, None] * clocks[:, None, :]
        cov += variance[1] * integrated_covariance(clocks, fit["persistence_hours"])
        cov += max(variance[2], 1e-14) * np.eye(clocks.shape[1])
        increments = np.diff(np.diff(cov, axis=1), axis=2)
        weights = np.linalg.solve(
            increments[:, :-1, :-1], increments[:, :-1, -1, None]
        )[:, :, 0]
        residual = np.diff(mass[batch], axis=1) - mu[batch, None] * dt[:, :-1]
        output[batch] = mu[batch] * dt[:, -1] + np.einsum("ij,ij->i", weights, residual)
    return output


def apply_kinetics(times, mass, fit, mu):
    if len(mu) != len(mass):
        raise ValueError("Missing expected cell growth rates")
    # Forecasting is linear in observations for a fixed clock geometry. Get the five
    # readout coefficients once for each native schedule; cells retain their own observations.
    schedules, index = np.unique(times, axis=0, return_inverse=True)
    if len(schedules) > 16:
        return irregular_kinetics(times, mass, fit, mu)
    out = np.empty(len(times))
    for k, t in enumerate(schedules):
        selected = index == k
        opts = fit["persistence_hours"], fit["variance"]
        weights = np.array(
            [conditional_change(t, row, 4, 0.0, *opts) for row in np.eye(len(t))]
        )
        drift = conditional_change(t, np.zeros_like(t), 4, 1.0, *opts)
        out[selected] = mass[selected] @ weights + mu[selected] * drift
    return out


def early_field(frame):
    times, mass = read_early(frame)
    outputs = shapes(times, mass)
    # This forecast may use other early tracks in the same receiving acquisition. Each
    # competing supervised method can use these group summaries explicitly as features.
    reference = estimate_dynamics(times, mass, physical_weights(frame))
    group_velocity = np.empty(len(frame))
    ranks = np.empty(len(frame))
    logmass = np.median(mass, axis=1)
    for idx in frame.groupby(
        ["site", "line", "acquisition"], sort=True
    ).indices.values():
        w = physical_weights(frame.iloc[idx])
        rate = (mass[idx, -1] - mass[idx, 0]) / (times[idx, -1] - times[idx, 0])
        group_velocity[idx] = w @ rate
        ranks[idx] = (rankdata(logmass[idx]) - 0.5) / len(idx)
    mean = np.full(len(frame), reference["mean_velocity"])
    growth = apply_kinetics(times, mass, reference, mean)
    local = apply_kinetics(times, mass, reference, group_velocity)
    outputs["mass_rate/global_prior"] = growth
    outputs["mass_rate/local_prior"] = local
    outputs["mass_rate/mean_velocity_only"] = group_velocity * (4 - times[:, -1])
    outputs["mass_rate/denoised_population_velocity"] = apply_kinetics(
        times, mass, {**reference, "variance": [0.0, 0.0, 1.0]}, group_velocity
    )
    outputs["mass_rate/persistent_slope"] = apply_kinetics(
        times,
        mass,
        {
            **reference,
            "variance": [sum(reference["variance"][:2]), 0.0, reference["variance"][2]],
        },
        group_velocity,
    )
    outputs["mass_rate/no_readout_noise"] = apply_kinetics(
        times,
        mass,
        {**reference, "variance": [*reference["variance"][:2], 1e-13]},
        group_velocity,
    )
    outputs["population/24h_doubling"] = (4 - times[:, -1]) / 24.0
    features = np.column_stack(
        [
            mass[:, -1],
            logmass,
            ranks,
            group_velocity,
            mean,
            mass - mass[:, -1, None],
            np.diff(times, axis=1),
            *outputs.values(),
        ]
    )
    return outputs, features, reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.early, keep_default_na=False, float_precision="round_trip")
    if frame.track_id.duplicated().any():
        raise ValueError("Duplicate physical track")
    bank, features, fit = early_field(frame)
    keys = list(bank)
    np.savez_compressed(
        args.output,
        ids=frame.track_id.to_numpy(str),
        names=np.asarray(keys),
        values=np.column_stack(list(bank.values())),
        features=features,
        early_fit=np.array(json.dumps(fit, allow_nan=False)),
    )
