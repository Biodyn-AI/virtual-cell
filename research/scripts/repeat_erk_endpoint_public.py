"""Run original public predictors with the same causal endpoint history as the project."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erk_endpoint_history import endpoint_histories
from repeat_erk_pulse_benchmarks import compact_context, matrices
from repeat_erk_pulse_kinetics import observation_weights
from repeat_erk_pulse_public import (
    causal_templates,
    context_for_group,
    event_panels,
    save_bank,
)

TASKS = ("boosted", "tabicl", "tabdpt", "kumo_small", "kumo_medium", "kumo_large")


def append_endpoint_inputs(train, query, x, q):
    history = endpoint_histories(pd.concat([train, query], ignore_index=True))
    earlier, later = history.iloc[: len(train)], history.iloc[len(train) :]
    return (
        np.c_[x, earlier],
        np.c_[q, later],
        earlier.endpoint_anchor.to_numpy(),
        later.endpoint_anchor.to_numpy(),
    )


def run(parent, root, task, weight):
    out = root / "parts" / (task + ".npz")
    if out.exists():
        return
    train, query = event_panels(parent)
    x, q = matrices(train, query)
    template, forecast = causal_templates(train, query)
    x, q, base, finish = append_endpoint_inputs(
        train, query, np.c_[x, template], np.c_[q, forecast]
    )
    y = train.response.to_numpy()
    if task == "boosted":
        from repeat_dry_mass_models import booster

        save_bank(
            out, query.id, booster(x, y, q, base, finish, observation_weights(train))
        )
        return
    from repeat_turnover_sparse_predict import public

    all_held = np.arange(len(query))
    scopes = [("balanced", "all", compact_context(train, 4096), all_held)]
    for (acquisition, dose), group in query.groupby(
        ["acquisition", "dose_rank"], sort=True
    ).indices.items():
        ref = context_for_group(train, acquisition, dose, 4096)
        scopes.append(("acquisition_dose", f"{acquisition}_{dose:.8f}", ref, group))
    forecasts = {}
    for scope, name, fit, test in scopes:
        for mode in ("direct", "residual"):
            path = root / "public_parts" / task / scope / (name + "_" + mode + ".npz")
            if not path.exists():
                target = y[fit] if mode == "direct" else y[fit] - base[fit]
                offset = 0 if mode == "direct" else finish[test]
                predictions = public(x[fit], target, q[test], task, weight)
                save_bank(
                    path,
                    query.id.iloc[test],
                    {n: v + offset for n, v in predictions.items()},
                    train_ids=train.id.to_numpy(str)[fit],
                )
            with np.load(path) as bank:
                if not np.array_equal(
                    bank["ids"], query.id.iloc[test]
                ) or not np.array_equal(bank["train_ids"], train.id.iloc[fit]):
                    raise ValueError("Changed matched input roster")
                for i, label in enumerate(bank["names"]):
                    key = f"{scope}/{mode}/{label}"
                    forecasts.setdefault(key, np.full(len(query), np.nan))[test] = bank[
                        "values"
                    ][:, i]
            print(task, scope, name, mode, len(test), flush=True)
    save_bank(out, query.id, forecasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    run(args.parent, args.root, args.task, args.weights)
