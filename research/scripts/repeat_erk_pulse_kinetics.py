"""Fit the registered MCF10A reporter response to historical physical events."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

NOMINEE = "virtual_cell/individual_reporter_response"
KEYS = ["site", "acquisition", "field", "minute"]
CELL = ["site", "field", "track"]


def observation_weights(frame):
    weight = np.full(len(frame), 1 / frame.site.nunique())
    for level in range(1, len(KEYS)):
        weight /= (
            frame.groupby(KEYS[:level], sort=False)[KEYS[level]]
            .transform("nunique")
            .to_numpy()
        )
    weight /= frame.groupby(KEYS, sort=False).minute.transform("size").to_numpy()
    return weight


def historical_split(frame):
    validate = np.zeros(len(frame), dtype=bool)
    for positions in frame.groupby("field", sort=False).indices.values():
        minutes = frame.minute.iloc[positions].to_numpy()
        distinct = np.unique(minutes)
        if len(distinct) >= 3:
            validate[positions] = minutes >= distinct[2 * len(distinct) // 3]
    return ~validate, validate


def population_features(frame, activation, levels, start_state):
    arrays = [activation]
    if start_state:
        for col in ("relative_start", "pretrend"):
            observed = frame[col].to_numpy(float)
            arrays.extend([observed, activation * observed])
    for label, available in levels.items():
        for value in available:
            mask = frame[label].eq(value).to_numpy(float)
            arrays.extend([mask, mask * activation])
    return np.column_stack(arrays)


def population(train, query, activation, new_activation, start_state=True):
    levels = {label: sorted(set(train[label])) for label in ("site", "acquisition")}
    x = population_features(train, activation, levels, start_state)
    xq = population_features(query, new_activation, levels, start_state)
    weights = observation_weights(train) * len(train[KEYS].drop_duplicates())
    model = Ridge(alpha=1.0).fit(
        x, train.response.to_numpy(float), sample_weight=weights
    )
    return model.predict(x), model.predict(xq)


def individual_amplitude(train, activation, residual, query):
    # Cross-products across distinct pulses estimate repeatable variation in
    # amplitude; the within-cell residual estimates uncertainty of a single read.
    tab = train[CELL].copy()
    ar = activation * residual
    a2 = activation**2
    tab["n"], tab["ar"], tab["a2"] = 1, ar, a2
    tab["ar2"], tab["a4"], tab["r2"] = ar**2, a2**2, residual**2
    cells = tab.groupby(CELL, sort=False).sum().reset_index()
    cells["amplitude"] = 0.0
    estimates = {}
    for site, ix in cells.groupby("site", sort=False).indices.items():
        part = cells.iloc[ix]
        pairs = part[(part.n >= 2) & (part.a2 > 0)]
        observed = float((pairs.ar**2 - pairs.ar2).sum())
        exposure = float((pairs.a2**2 - pairs.a4).sum())
        between = max(0.0, observed / exposure) if exposure > 0 else 0.0
        within = float(
            np.maximum(0.0, pairs.r2 - pairs.ar**2 / pairs.a2).sum()
            / max(1, (pairs.n - 1).sum())
        )
        if between > 0:
            denom = part.a2.to_numpy() + within / between
            cells.loc[ix, "amplitude"] = np.divide(
                part.ar.to_numpy(), denom, out=np.zeros(len(part)), where=denom > 0
            )
        estimates[site] = {
            "paired_cells": len(pairs),
            "between": between,
            "within": within,
        }
    out = query[CELL].merge(
        cells[CELL + ["amplitude"]],
        on=CELL,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    return out.amplitude.fillna(0.0).to_numpy(), estimates


def activation_column(half, tau):
    return f"activation_{half:g}_{tau}"


def select_response(train):
    fit, valid = historical_split(train)
    if not valid.any():
        raise ValueError("No complete later calibration events for kinetic selection")
    source, later = train.iloc[np.flatnonzero(fit)], train.iloc[np.flatnonzero(valid)]
    weights = observation_weights(later)
    trials = {}
    for half in (0.25, 1.0, 4.0):
        for tau in (5, 15, 30):
            name = activation_column(half, tau)
            _, fitted = population(
                source, later, source[name].to_numpy(), later[name].to_numpy()
            )
            trials[half, tau] = float(
                weights @ np.abs(fitted - later.response.to_numpy())
            )
    return min(trials, key=trials.get), {
        activation_column(*k): v for k, v in trials.items()
    }


def kinetic_forecasts(train, query, ode_column=None):
    if not query.response.isna().all() or set(train.role) != {"calibration"}:
        raise ValueError(
            "Receiving outcomes must be masked and training rows historical"
        )
    train = train[train.response.notna()].reset_index(drop=True)
    if (
        not np.isfinite(train.response).all()
        or train.id.duplicated().any()
        or query.id.duplicated().any()
    ):
        raise ValueError("Invalid measured decision register")
    last = train.groupby("field").minute.max()
    first = query.groupby("field").minute.min()
    shared = first.index.intersection(last.index)
    if (last.loc[shared] >= first.loc[shared]).any():
        raise ValueError("A receiving field contains a nonhistorical calibration event")
    (half, tau), trials = select_response(train)
    name = activation_column(half, tau)
    main = (train[name].to_numpy(), query[name].to_numpy())
    no_recovery = tuple(
        f.relative_level.to_numpy() / (half + f.relative_level.to_numpy())
        for f in (train, query)
    )
    models = [
        (NOMINEE, main, True),
        ("virtual_cell/without_recovery", no_recovery, True),
        ("virtual_cell/without_start", main, False),
    ]
    if ode_column:
        models.append(
            (
                "curie_ode/individual_reporter_response",
                (train[ode_column].to_numpy(), query[ode_column].to_numpy()),
                True,
            )
        )
    predictions, variance = {}, {}
    for label, (a, b), start in models:
        source, future = population(train, query, a, b, start)
        amplitude, estimates = individual_amplitude(
            train, a, train.response.to_numpy() - source, query
        )
        predictions[label] = future + b * amplitude
        variance[label] = estimates
        if label == NOMINEE:
            predictions["virtual_cell/without_personal_amplitude"] = future
        if label.startswith("curie_ode/"):
            predictions["curie_ode/population_calibrated"] = future
            predictions["curie_ode/direct_nuclear_readout"] = b
    return predictions, {
        "half_level": half,
        "recovery_minutes": tau,
        "historical_losses": trials,
        "historical_amplitude_variance": variance,
    }
