"""Reproduce the original public tabular and chronological ERK comparators."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_erk_pulse_benchmarks import calibrated_reference, compact_context, matrices
from repeat_erk_pulse_kinetics import kinetic_forecasts, observation_weights
from repeat_erk_pulse_source import digest


def event_panels(root, variant="primary"):
    registry = json.loads((root / "events/registry.json").read_text())
    frames = []
    for field, arms in sorted(registry.items()):
        actual = variant if variant in arms else "primary"
        if "sha256" not in arms[actual]:
            continue
        path = root / "events" / actual / (field + ".csv.gz")
        if digest(path) != arms[actual]["sha256"]:
            raise ValueError("Changed original masked event file")
        frames.append(pd.read_csv(path, float_precision="round_trip"))
    frame = pd.concat(frames, ignore_index=True)
    if (
        frame.id.duplicated().any()
        or frame.loc[frame.role == "held", "response"].notna().any()
    ):
        raise ValueError("Receiving outcomes must be masked")
    return (
        frame[(frame.role == "calibration") & frame.response.notna()].reset_index(
            drop=True
        ),
        frame[frame.role == "held"].reset_index(drop=True),
    )


def context_for_group(train, acquisition, level, size):
    match = ((train.acquisition == acquisition) & (train.dose_rank == level)).to_numpy()
    inside, outside = np.flatnonzero(match), np.flatnonzero(~match)
    if len(inside) >= size:
        return inside[compact_context(train.iloc[inside], size)]
    return np.sort(
        np.r_[
            inside,
            outside[
                compact_context(
                    train.iloc[outside], min(size - len(inside), len(outside))
                )
            ],
        ]
    )


def causal_templates(train, query):
    # For calibration exemplars, estimate the dose response without *any* of
    # the cells at the exemplar's physical field/event.
    by_event = (
        train[["field", "minute"]].drop_duplicates().sort_values(["field", "minute"])
    )
    by_event["fold"] = by_event.groupby("field").cumcount() % 4
    fold = (
        train[["field", "minute"]]
        .merge(by_event, how="left", validate="many_to_one")
        .fold.to_numpy()
    )
    expected = np.zeros(len(train))
    for k in range(4):
        test, fit = fold == k, fold != k
        if test.any() and fit.any():
            expected[test] = calibrated_reference(
                train.iloc[np.flatnonzero(fit)],
                train.iloc[np.flatnonzero(test)],
                ["acquisition", "dose_rank"],
            )
    other = calibrated_reference(train, query, ["acquisition", "dose_rank"])

    def personal(f, prior):
        n = f.history_count.to_numpy()
        y = f.personal_median.to_numpy()
        return np.where(
            np.isfinite(y), (n * np.nan_to_num(y) + 4 * prior) / (n + 4), prior
        )

    return personal(train, expected), personal(query, other)


def save_bank(path, ids, forecasts, **evidence):
    names = sorted(forecasts)
    vals = np.column_stack([forecasts[n] for n in names])
    if not np.isfinite(vals).all() or len(vals) != len(ids):
        raise ValueError("Incomplete numerical forecast")
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    with temp.open("xb") as stream:
        np.savez_compressed(
            stream,
            ids=np.asarray(ids, str),
            names=np.asarray(names, str),
            values=vals,
            **evidence,
        )
    try:
        os.link(temp, path)
    except FileExistsError:
        with np.load(path) as old, np.load(temp) as new:
            if set(old.files) != set(new.files) or any(
                not np.array_equal(old[k], new[k]) for k in new.files
            ):
                raise ValueError(f"Different forecast already present in {path.name}")
    finally:
        temp.unlink()


def run(root, task, weight):
    dest = root / "parts/primary" / (task + ".npz")
    if dest.exists():
        return
    train, query = event_panels(root)
    x, q = matrices(train, query)
    base, finish = causal_templates(train, query)
    x, q = np.c_[x, base], np.c_[q, finish]
    y = train.response.to_numpy()
    small = compact_context(train, 4096)
    if task == "matched_context":
        pred, details = kinetic_forecasts(train.iloc[small], query)
        save_bank(
            dest,
            query.id,
            {"cal4096/" + k: v for k, v in pred.items()},
            train_ids=train.id.to_numpy(str)[small],
            details=json.dumps(details, allow_nan=False),
        )
        return
    if task == "boosted":
        from repeat_dry_mass_models import booster

        pred = booster(x, y, q, base, finish, observation_weights(train))
        save_bank(dest, query.id, pred)
        return
    if task.startswith("chronos"):
        import torch
        from sklearn.linear_model import Ridge

        torch.set_num_threads(1)
        if task == "chronos3":
            from chronos import Chronos3Pipeline as Pipeline
        else:
            from chronos import Chronos2Pipeline as Pipeline
        pipe = Pipeline.from_pretrained(str(weight), device_map="cpu", dtype=torch.float32)
        ref = train.iloc[small]
        rows = pd.concat([ref, query], ignore_index=True)
        histories = np.log2(
            rows[["pre_6", "pre_4", "pre_2"]].to_numpy()
            / rows.baseline.to_numpy()[:, None]
        )
        med_idx = list(pipe.quantiles).index(0.5)
        mid = [i for i, p in enumerate(pipe.quantiles) if 0.1 <= p <= 0.9]
        projected = np.empty((len(rows), 2))
        for start in range(0, len(rows), 128):
            batch = [
                r[None, :].astype(np.float32) for r in histories[start : start + 128]
            ]
            prediction = pipe.predict(
                batch, prediction_length=6, batch_size=64, cross_learning=False
            )
            for j, item in enumerate(prediction):
                v = np.asarray(item)[0, :, -1]
                projected[start + j] = [-v[med_idx], -v[mid].mean()]
        pred = {}
        for j, label in enumerate(("median", "central_mean")):
            prior = projected[:, j]
            pred["native/" + label] = prior[len(ref) :]
            ref_x = np.c_[base[small], prior[: len(ref)], x[small, 0]]
            q_x = np.c_[finish, prior[len(ref) :], q[:, 0]]
            pred["calibrated/" + label] = Ridge(4.0).fit(ref_x, y[small]).predict(q_x)
        save_bank(dest, query.id, pred, train_ids=train.id.to_numpy(str)[small])
        return
    from repeat_turnover_sparse_predict import public

    pred = {}
    all_q = np.arange(len(query))
    for scope in ("balanced", "acquisition_dose"):
        groups = (
            [("all", small, all_q)]
            if scope == "balanced"
            else [
                (
                    f"{group[0]}_{group[1]:.8f}",
                    context_for_group(train, *group, 4096),
                    idx,
                )
                for group, idx in query.groupby(
                    ["acquisition", "dose_rank"], sort=True
                ).indices.items()
            ]
        )
        for label, ref, qi in groups:
            for mode in ("direct", "residual"):
                partial = (
                    root / "public_parts" / task / scope / (label + "_" + mode + ".npz")
                )
                if not partial.exists():
                    target = y[ref] if mode == "direct" else y[ref] - base[ref]
                    field = public(x[ref], target, q[qi], task, weight)
                    offset = 0 if mode == "direct" else finish[qi]
                    save_bank(
                        partial,
                        query.id.to_numpy()[qi],
                        {k: v + offset for k, v in field.items()},
                        train_ids=train.id.to_numpy(str)[ref],
                    )
                with np.load(partial) as bank:
                    if not np.array_equal(
                        bank["ids"], query.id.to_numpy()[qi]
                    ) or not np.array_equal(
                        bank["train_ids"], train.id.to_numpy()[ref]
                    ):
                        raise ValueError("Changed public inference context")
                    for j, n in enumerate(bank["names"]):
                        key = "/".join([scope, mode, n])
                        pred.setdefault(key, np.full(len(query), np.nan))[qi] = bank[
                            "values"
                        ][:, j]
                print(task, scope, label, mode, len(ref), len(qi), flush=True)
    save_bank(dest, query.id, pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "task",
        choices=[
            "matched_context",
            "boosted",
            "chronos2",
            "chronos3",
            "tabicl",
            "tabdpt",
            "kumo_small",
            "kumo_medium",
            "kumo_large",
        ],
    )
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    run(a.root, a.task, a.weights)
