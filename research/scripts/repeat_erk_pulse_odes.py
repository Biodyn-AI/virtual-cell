"""Published Curie ODE and linear dynamic controls for previously logged ERK events."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from repeat_erk_pulse_kinetics import (
    individual_amplitude,
    observation_weights,
    population,
)
from repeat_erk_pulse_public import event_panels, save_bank
from repeat_erk_pulse_source import digest


def impulse_memory(pulses, levels, tau):
    state = 0.0
    previous = None
    response = {}
    for minute, level in zip(pulses, levels, strict=True):
        if previous is not None:
            state *= np.exp(-(minute - previous) / tau)
        state += level
        response[minute] = state
        previous = minute
    return response


def original_readout(frame, curves):
    reference = (
        curves[curves.minutes == 10].set_index("logged_duration").log2_nuclear_change
    )
    if reference.index.duplicated().any():
        raise ValueError("Duplicate published ODE condition")
    # Both original Curie logs used the same power setting. Their recorded
    # durations can be mapped directly to the authors' simulator convention.
    duration = np.where(
        frame.site == "Curie", frame.logged_level.to_numpy() / 10, 700.0
    )
    forecast = reference.reindex(duration).to_numpy()
    if not np.isfinite(forecast).all():
        raise ValueError("No published-model prediction at a recorded duration")
    return forecast


def dynamics_bank(root, variant):
    train, query = event_panels(root, variant)
    curves = pd.read_csv(
        root / "repro/curie_ode_response.csv", float_precision="round_trip"
    )
    if len(curves) != 440 or set(curves.minutes) != set(range(40)):
        raise ValueError("Incomplete original deterministic simulation")
    prior, forecast = (original_readout(frame, curves) for frame in (train, query))
    weight = observation_weights(train) * len(
        train[["field", "minute"]].drop_duplicates()
    )
    straight = Ridge(1.0).fit(prior[:, None], train.response, sample_weight=weight)
    source, future = population(train, query, prior, forecast)
    amplitude, variance = individual_amplitude(
        train, prior, train.response.to_numpy() - source, query
    )
    field = {
        "published/direct_nuclear_readout": forecast,
        "published/affine": straight.predict(forecast[:, None]),
        "published/initial_state_calibrated": future,
        "published/individual": future + forecast * amplitude,
    }
    memory = {}
    registry = json.loads((root / "fields/early_registry.json").read_text())
    for name in sorted(set(train.field) | set(query.field)):
        record = root / "fields" / name / "source_registry.json"
        if digest(record) != registry[name]:
            raise ValueError("Different pulse schedule")
        info = json.loads(record.read_text())["field"]
        levels = np.asarray(info["levels"]) / np.median(info["levels"])
        for tau in (5, 15, 30):
            for minute, value in impulse_memory(info["pulses"], levels, tau).items():
                memory[name, minute, tau] = value

    def design(frame, autoregressive):
        columns = [frame.relative_level.to_numpy()]
        for tau in (5, 15, 30):
            columns.append(
                np.array(
                    [
                        memory[f, t, tau]
                        for f, t in zip(frame.field, frame.minute, strict=True)
                    ]
                )
            )
        if autoregressive:
            columns.extend(
                [
                    frame.relative_start.to_numpy(),
                    frame.pretrend.to_numpy(),
                    frame.precurve.to_numpy(),
                    frame.personal_median.fillna(0.0).to_numpy(),
                    frame.history_count.to_numpy() > 0,
                ]
            )
        for site in sorted(set(train.site)):
            columns.append(frame.site.eq(site).to_numpy())
        return np.column_stack(columns)

    for tag, use_history in (("schedule", False), ("ARX", True)):
        x, q = design(train, use_history), design(query, use_history)
        field["linear_system/" + tag] = (
            Ridge(1.0).fit(x, train.response, sample_weight=weight).predict(q)
        )
    dest = root / "parts" / variant / "published_dynamics.npz"
    save_bank(
        dest,
        query.id,
        field,
        ode_sha256=digest(root / "repro/curie_ode_response.csv"),
        variance=json.dumps(variance, allow_nan=False),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("variant", choices=("primary", "one_frame"))
    a = p.parse_args()
    dynamics_bank(a.root, a.variant)
