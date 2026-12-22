"""Test common optical drift on a chronological block of previously available responses."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from repeat_dry_mass_score import immutable
from repeat_erk_endpoint_history import endpoint_histories, model_fields
from repeat_erk_pulse_benchmarks import classical_forecasts, matrices
from repeat_erk_pulse_events import event_table
from repeat_erk_pulse_kinetics import observation_weights
from repeat_erk_pulse_review import acquisition_inference
from repeat_erk_pulse_source import digest

NOMINEE = "field_state/full/absolute_error/response_residual"


def split_pulses(pulses):
    if len(pulses) < 4:
        return list(pulses), []
    boundary = len(pulses) * 2 // 3
    return list(pulses[:boundary]), list(pulses[boundary:])


def shared_state(frame, history):
    observed = history.endpoint_effective_history.gt(0)
    shift = (
        frame.log_start - history.past_log_endpoint - history.weighted_response
    ).where(observed)
    group = [frame.field, frame.minute]
    median = shift.groupby(group).transform("median").fillna(0)
    return pd.DataFrame(
        {
            "field_shift": median,
            "individual_shift": (shift - median).fillna(0),
            "shift_percentile": shift.groupby(group).rank(pct=True).fillna(0.5),
            "typical_pretrend": frame.pretrend.groupby(group).transform("median"),
            "typical_log_baseline": frame.log_start.groupby(group).transform("median"),
            "personal_coverage": observed.groupby(group).transform("mean"),
        },
        index=frame.index,
    )


def earlier_blocks(parent):
    registry = json.loads((parent / "events/registry.json").read_text())
    states = json.loads((parent / "fields/early_registry.json").read_text())
    tables, outcomes = [], []
    for field, variants in sorted(registry.items()):
        saved = variants["primary"]
        if not saved.get("calibration", 0):
            continue
        folder = parent / "fields" / field
        physical = folder / "source_registry.json"
        if digest(physical) != states[field]:
            raise ValueError("Original calibration clocks differ")
        record = json.loads(physical.read_text())
        if digest(folder / "early.csv.gz") != record["early_sha256"]:
            raise ValueError("Earlier optical source differs")
        design = record["field"].copy()
        past, block = split_pulses(design["events"]["calibration"])
        design["events"] = {"calibration": past, "held": block}
        admissible = {t + lag for t in past for lag in (-6, -4, -2, 10)}
        admissible.update(t + lag for t in block for lag in (-6, -4, -2))
        if admissible & {t + 10 for t in block}:
            raise ValueError("A historical evaluation target overlaps a feature")
        early = pd.read_csv(folder / "early.csv.gz", float_precision="round_trip")
        rebuilt = event_table(early[early.minute.isin(admissible)], design, field)
        path = parent / "events/primary" / (field + ".csv.gz")
        if digest(path) != saved["sha256"]:
            raise ValueError("Original calibration decisions differ")
        source = pd.read_csv(
            path, usecols=["id", "role", "response"], float_precision="round_trip"
        )
        truth = source[source.role == "calibration"].set_index("id").response
        if set(truth.index) != set(rebuilt.id) or rebuilt.id.duplicated().any():
            raise ValueError("Reconstruction changed an earlier decision")
        query = rebuilt[rebuilt.role == "held"]
        outcomes.append(truth.reindex(query.id))
        tables.append(rebuilt)
    return pd.concat(tables, ignore_index=True), pd.concat(outcomes)


def issue(frame):
    train = frame[frame.role == "calibration"]
    query = frame[frame.role == "held"]
    if query.response.notna().any():
        raise ValueError("A reserved response entered the fit")
    history = endpoint_histories(frame)
    field = shared_state(frame, history)
    fits = train[train.response.notna()]
    x, q = matrices(fits, query)
    weight = observation_weights(fits) * len(fits)
    out = {}
    for label, extra in (
        ("individual_only", history),
        ("full", pd.concat([history, field], axis=1)),
    ):
        predictors = np.c_[x, extra.loc[fits.index]]
        future = np.c_[q, extra.loc[query.index]]
        for loss in ("absolute_error", "squared_error"):
            for kind in ("direct", "response_residual"):
                anchor = (
                    history.weighted_response
                    if kind == "response_residual"
                    else pd.Series(0.0, index=frame.index)
                )
                model = HistGradientBoostingRegressor(
                    loss=loss,
                    max_iter=120,
                    max_leaf_nodes=15,
                    min_samples_leaf=30,
                    early_stopping=False,
                    random_state=41,
                )
                model.fit(
                    predictors,
                    fits.response - anchor.loc[fits.index],
                    sample_weight=weight,
                )
                out["field_state/" + "/".join((label, loss, kind))] = (
                    model.predict(future) + anchor.loc[query.index].to_numpy()
                )
    out.update(
        {"classical/" + k: v for k, v in classical_forecasts(train, query).items()}
    )
    out.update({"endpoint/" + k: v for k, v in model_fields(train, query).items()})
    return query, out


def compare(parent, root):
    frame, truth = earlier_blocks(parent)
    query, out = issue(frame)
    if not np.array_equal(query.id, truth.index):
        raise ValueError("Changed target order")
    names = sorted(out)
    forecast = np.column_stack([out[n] for n in names])
    if not np.isfinite(forecast).all():
        raise ValueError("Nonfinite earlier prediction")
    bank = root / "repro/field_state_block_predictions.npz"
    np.savez_compressed(
        bank,
        ids=query.id.to_numpy(str),
        names=np.asarray(names, str),
        values=forecast,
        response=truth.to_numpy(),
    )
    scores = {}
    cols = ["acquisition", "field", "minute"]
    for site, ix in query.groupby("site", sort=False).indices.items():
        valid = ix[np.isfinite(truth.iloc[ix])]
        group = query.iloc[valid]
        errors = pd.DataFrame(
            np.abs(forecast[valid] - truth.to_numpy()[valid, None]),
            columns=names,
            index=pd.MultiIndex.from_frame(group[cols]),
        )
        events = errors.groupby(level=cols).mean()
        dates = (
            events.groupby(level=cols[:2]).mean().groupby(level="acquisition").mean()
        )
        report = acquisition_inference(dates, NOMINEE)
        report.pop("family_adjusted_lower")
        report["by_dose_rank"] = {}
        for level, rows in group.groupby("dose_rank").indices.items():
            sub = (
                errors.iloc[rows]
                .groupby(level=cols)
                .mean()
                .groupby(level=cols[:2])
                .mean()
                .groupby(level="acquisition")
                .mean()
            )
            report["by_dose_rank"][str(level)] = sub.mean().to_dict()
        report.update(
            issued=len(ix),
            measured=len(valid),
            field_pulses=len(events),
            fields=group.field.nunique(),
        )
        scores[site] = report
    immutable(
        root / "field_state_block_development.json",
        {
            "reports": scores,
            "methods": len(names),
            "training_cells": int((frame.role == "calibration").sum()),
            "hypothesis_sha256": digest(root / "repro/field_state_development.md"),
            "bank_sha256": digest(bank),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    compare(args.parent, args.root)
