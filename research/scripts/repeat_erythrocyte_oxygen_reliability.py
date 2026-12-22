"""Qualify pressure-dependent reference uncertainty using historical participants only."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_oxygen_binding import binding
from repeat_erythrocyte_oxygen_experiment import (
    features,
    fitted,
    historical_frame,
    inputs,
    matrices,
    objective,
    patient_weights,
    split_folds,
)
from scipy.special import ndtr
from sklearn.linear_model import Ridge


def reliability_curve(
    current, reference, observed, curve, prior, relative_error, noise, retention
):
    grid = np.linspace(-0.7, 0.7, 61)[None, :]
    reference = np.asarray(reference)[:, None, :]
    midpoint = binding(reference, curve, grid)
    # This is the pressure derivative of the complete binding equation, including
    # pressure-dependent cooperativity and correction terms in the native curves.
    high, low = reference.copy(), reference.copy()
    high[:, :, 0] *= np.exp(0.001)
    low[:, :, 0] *= np.exp(-0.001)
    slope = (binding(high, curve, grid) - binding(low, curve, grid)) / 0.002
    scale = np.hypot(slope * relative_error, noise)
    upper = np.where(observed >= 99.75, np.inf, observed + 0.25)[:, None]
    lower = np.where(observed <= 0.25, -np.inf, observed - 0.25)[:, None]
    likelihood = ndtr((upper - midpoint) / scale) - ndtr((lower - midpoint) / scale)
    contamination = ndtr((upper - midpoint) / 8) - ndtr((lower - midpoint) / 8)
    weights = (0.9 * likelihood + 0.1 * contamination + 1e-14) * np.exp(
        -0.5 * (grid / prior) ** 2
    )
    weights /= weights.sum(axis=1, keepdims=True)
    # Two equal-variance latent shifts with the stated correlation have this
    # conditional distribution. Retention zero eliminates all reference influence.
    nodes, probability = np.polynomial.hermite.hermgauss(5)
    future = np.zeros_like(midpoint)
    for position, mass in zip(nodes, probability / np.sqrt(np.pi), strict=True):
        shift = retention * grid + prior * np.sqrt(2 * (1 - retention**2)) * position
        future += mass * binding(current[:, None, :], curve, shift)
    return (weights * future).sum(axis=1)


def candidate_field(frame):
    current, reference, observed = inputs(frame)
    names, estimates = [], []
    for curve, prior, sensor, noise, retention in product(
        ("severinghaus", "dash"),
        (0.07, 0.15),
        (0.0, 0.04, 0.12),
        (0.75, 2.0),
        (0.0, 0.5, 1.0),
    ):
        names.append(
            f"reliable/{curve}/sd{prior}/pressure{sensor}/noise{noise}/retention{retention}"
        )
        estimates.append(
            reliability_curve(
                current, reference, observed, curve, prior, sensor, noise, retention
            )
        )
    return names, np.column_stack(estimates)


def experiment(observations, destination, history_receipt):
    raw = pd.read_csv(observations, dtype={"person": str, "original": str})
    frame = historical_frame(raw, "conditional")
    legacy, fixed = matrices(frame)
    candidates, native = candidate_field(frame)
    _, basis = features(frame)
    y = frame.so2.to_numpy(float)
    nominal = json.loads(history_receipt.read_text())["nominee"]
    # Reuse the exact historical participant folds and cohort weights. The second
    # test excludes all participants from the receiving historical cohort when fitting.
    splits = {
        "patient_folds": split_folds(frame),
        "whole_cohorts": frame.cohort.to_numpy(),
    }
    reports = {}
    prediction_fields = {}
    for design, roles in splits.items():
        adjusted = np.empty_like(native)
        legacy_fitted = {}
        for role in np.unique(roles):
            test = roles == role
            train = ~test
            expected = fitted(
                frame.loc[train], frame.loc[test], fixed[train], fixed[test], legacy
            )
            for k, v in expected.items():
                legacy_fitted.setdefault(k, np.empty(len(y)))[test] = v
            regression = Ridge(alpha=2, fit_intercept=False).fit(
                basis[train],
                y[train, None] - native[train],
                sample_weight=patient_weights(frame.loc[train]),
            )
            adjusted[test] = np.clip(
                native[test] + regression.predict(basis[test]), 0, 100
            )
        methods = (
            legacy
            + list(legacy_fitted)
            + candidates
            + ["smooth2/" + k for k in candidates]
        )
        assembled = np.column_stack([fixed, *legacy_fitted.values(), native, adjusted])
        metrics = objective(frame, np.abs(assembled - y[:, None]), "conditional")
        reports[design] = {
            m: {cohort: float(values[i]) for cohort, values in metrics.items()}
            for i, m in enumerate(methods)
        }
        prediction_fields[design] = assembled
    first = reports["patient_folds"]
    eligible = [
        n
        for n in methods
        if "reliable/" in n and "/pressure0.0/" not in n and n.endswith("/retention0.5")
    ]
    winner = min(eligible, key=lambda n: (np.mean(list(first[n].values())), n))
    previous = [n for n in methods if "reliable/" not in n]
    best = min(previous, key=lambda n: (np.mean(list(first[n].values())), n))
    comparisons = {}
    for name in ("Boston", "eICU"):
        scores = reports["whole_cohorts"]
        challenger = min(previous, key=lambda n: (scores[n][name], n))
        comparisons[name] = {
            "candidate": scores[winner][name],
            "original_nominee": scores[nominal][name],
            "best_original": challenger,
            "best_original_MAE": scores[challenger][name],
        }
    historic_gain = np.mean(list(first[best].values())) - np.mean(
        list(first[winner].values())
    )
    passed = historic_gain > 0 and all(
        d["candidate"] < d["best_original_MAE"] for d in comparisons.values()
    )
    original_clock = dict(
        zip(raw.cohort + "/" + raw.original.astype(str), raw.clock, strict=True)
    )
    elapsed = []
    for row in frame.itertuples():
        start = original_clock[row.ref_id]
        if row.cohort == "Boston":
            elapsed.append(
                (pd.Timestamp(row.clock) - pd.Timestamp(start)).total_seconds() / 3600
            )
        else:
            elapsed.append((float(row.clock) - float(start)) / 60)
    if min(elapsed) < 0:
        raise ValueError("Reference and target history clocks were reversed")
    frame = frame.assign(hours=elapsed)
    clock_panels = {}
    for cohort, group in frame.groupby("cohort"):
        m = prediction_fields["whole_cohorts"]
        for label, cut in {
            "all": np.ones(len(group), dtype=bool),
            "through_6h": group.hours <= 6,
            "6h_to_24h": (group.hours > 6) & (group.hours <= 24),
            "after_24h": group.hours > 24,
        }.items():
            subset = group.loc[cut]
            if subset.empty:
                continue
            estimates = {}
            for n in [nominal, winner, best]:
                errors = np.abs(
                    m[subset.index, methods.index(n)] - subset.so2.to_numpy()
                )
                estimates[n] = float(
                    pd.Series(errors).groupby(subset.person.to_numpy()).mean().mean()
                )
            clock_panels[f"{cohort}/{label}"] = {
                "people": int(subset.person.nunique()),
                "specimens": len(subset),
                "median_hours": float(subset.hours.median()),
                "range_hours": [float(subset.hours.min()), float(subset.hours.max())],
                "MAE": estimates,
            }
    summary = {
        "selected": winner,
        "historical_nominee": nominal,
        "best_original": best,
        "candidate_aggregate": float(np.mean(list(first[winner].values()))),
        "best_original_aggregate": float(np.mean(list(first[best].values()))),
        "gain": float(historic_gain),
        "historical_methods": len(methods),
        "independent_historical_transfers": comparisons,
        "qualified_receiving_test": bool(passed),
        "clock_sensitivity": clock_panels,
        "full_scores": reports,
    }
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observations", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("history_receipt", type=Path)
    experiment(**vars(cli.parse_args()))
