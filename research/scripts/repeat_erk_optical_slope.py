"""Estimate how much each cell's pre-pulse brightness shift predicts its next response."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_endpoint_history import endpoint_histories
from repeat_erk_pulse_benchmarks import calibrated_reference
from repeat_erk_pulse_kinetics import observation_weights
from repeat_erk_pulse_review import acquisition_inference
from repeat_erk_pulse_source import digest

NOMINEE = "slope/site_pooled_with_empirical"


def optical_fit(shift, effect, controls, weights, fallback=0.0, fixed=None):
    """Estimate a bounded within-cell slope after partialling out the nuisance terms."""
    weight = np.sqrt(weights)
    design = controls * weight[:, None]
    x, y = shift * weight, effect * weight
    if fixed is None:
        residual_x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
        residual_y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        variance = float(residual_x @ residual_x)
        fixed = (
            float(np.clip(residual_x @ residual_y / variance, 0, 1))
            if variance > 1e-12
            else fallback
        )
    nuisance = np.linalg.lstsq(design, y - fixed * x, rcond=None)[0]
    return fixed, nuisance


def earlier_panel(root):
    registry = json.loads((root / "events/registry.json").read_text())
    frames = []
    for field, arms in sorted(registry.items()):
        if "sha256" not in arms["primary"]:
            continue
        path = root / "events/primary" / (field + ".csv.gz")
        if digest(path) != arms["primary"]["sha256"]:
            raise ValueError("Changed original historical recording")
        raw = pd.read_csv(path, float_precision="round_trip")
        if raw.loc[raw.role == "held", "response"].notna().any():
            raise ValueError("Receiving outcomes are available")
        cal = raw[raw.role == "calibration"].copy()
        clock = json.loads(
            (root / "fields" / field / "source_registry.json").read_text()
        )["field"]["events"]["calibration"]
        if len(clock) >= 3:
            cal.loc[cal.minute == clock[-1], "role"] = "held"
        frames.append(cal)
    all_rows = pd.concat(frames, ignore_index=True)
    later = all_rows.role == "held"
    truth = all_rows.response[later].to_numpy(copy=True)
    all_rows.loc[later, "response"] = np.nan
    return all_rows, truth


def evaluate(parent, root):
    frame, truth = earlier_panel(parent)
    with np.load(root / "historical.npz") as bank:
        q = frame[frame.role == "held"]
        if not np.array_equal(bank["ids"], q.id) or not np.array_equal(
            bank["response"], truth, equal_nan=True
        ):
            raise ValueError("Different historical challenge")
        ensemble = bank["values"][:, bank["names"].tolist().index("original/ensemble")]
    history = endpoint_histories(frame)
    count = history.endpoint_effective_history.to_numpy()
    prior = history.weighted_response.to_numpy()
    shift = np.where(
        count > 0,
        np.log2(frame.baseline.to_numpy())
        - history.past_log_endpoint.to_numpy()
        - prior,
        0.0,
    )
    effect = frame.response.to_numpy() - prior
    controls = np.column_stack(
        [np.ones(len(frame)), frame.dose_rank, np.log1p(frame.gap), frame.pretrend]
    )
    measured = (frame.role == "calibration").to_numpy() & np.isfinite(effect)
    train = measured & (count > 0)
    weights = observation_weights(frame[train])
    beta, _ = optical_fit(shift[train], effect[train], controls[train], weights)
    base = calibrated_reference(frame[measured], q, ["acquisition", "dose_rank"])
    forecasts = {
        name: base.copy()
        for name in (
            "zero",
            "unit",
            "shared",
            "site",
            "site_pooled",
            "site_no_dose_adjustment",
        )
    }
    coefficients = {}
    for site, query_idx in q.groupby("site").indices.items():
        fit = train & frame.site.eq(site).to_numpy()
        obs = frame[fit]
        weights = observation_weights(obs)
        n = obs.acquisition.nunique()
        slope, _ = optical_fit(
            shift[fit], effect[fit], controls[fit], weights, fallback=beta
        )
        pooled = (n * slope + beta) / (n + 1)
        orig = q.index.to_numpy()[query_idx]
        has = count[orig] > 0
        coefficients[site] = {
            "measured_with_history": len(obs),
            "dates": n,
            "site": slope,
            "pooled": pooled,
            "leave_one_acquisition_out": {},
        }
        for date in obs.acquisition.unique():
            select = fit & frame.acquisition.ne(date).to_numpy()
            if select.any():
                b, _ = optical_fit(
                    shift[select],
                    effect[select],
                    controls[select],
                    observation_weights(frame[select]),
                    fallback=beta,
                )
                coefficients[site]["leave_one_acquisition_out"][date] = b
        for label, fixed in (
            ("zero", 0.0),
            ("unit", 1.0),
            ("shared", beta),
            ("site", slope),
            ("site_pooled", pooled),
            ("site_no_dose_adjustment", None),
        ):
            cov = controls[:, :1] if label == "site_no_dose_adjustment" else controls
            b, c = optical_fit(
                shift[fit], effect[fit], cov[fit], weights, fallback=beta, fixed=fixed
            )
            forecasts[label][query_idx[has]] = (
                prior[orig[has]] + b * shift[orig[has]] + cov[orig[has]] @ c
            )
    full = {"slope/" + n: v for n, v in forecasts.items()}
    full.update(
        {
            "slope/" + n + "_with_empirical": 0.5 * (v + ensemble)
            for n, v in forecasts.items()
        }
    )
    labels = sorted(full)
    matrix = np.column_stack([full[n] for n in labels])
    old = json.loads((root / "historical_scores.json").read_text())["reports"]
    reports = {}
    for site, idx in q.groupby("site").indices.items():
        valid = idx[np.isfinite(truth[idx])]
        ix = pd.MultiIndex.from_frame(q.iloc[valid][["acquisition", "field", "minute"]])
        errors = pd.DataFrame(
            np.abs(matrix[valid] - truth[valid, None]), columns=labels, index=ix
        )
        dates = (
            errors.groupby(level=[0, 1, 2])
            .mean()
            .groupby(level=[0, 1])
            .mean()
            .groupby(level=0)
            .mean()
        )
        existing = pd.DataFrame.from_dict(old[site]["per_acquisition"], orient="index")
        report = acquisition_inference(
            pd.concat([dates, existing.loc[dates.index]], axis=1), NOMINEE
        )
        report.pop("family_adjusted_lower")
        report.update(issued=len(idx), measured=len(valid))
        reports[site] = report
    immutable(
        root / "optical_slope_development.json",
        {
            "pooled_slope": beta,
            "coefficients": coefficients,
            "reports": reports,
            "history_sha256": digest(root / "historical.npz"),
            "hypothesis_sha256": digest(root / "repro/optical_slope_development.md"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    evaluate(args.parent, args.root)
