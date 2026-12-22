"""Issue hourly and five-clock time-transfer comparators using only enrolled early counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth import CLOCKS, feature_packet, trajectories
from repeat_dense_growth_ablate import issue as transfer_ablation
from repeat_dense_growth_fit import packet, read_csv, save_parts
from repeat_dense_growth_reliability import posterior_curvature
from repeat_dense_growth_run import public
from repeat_dense_growth_trajectory import standard_curves
from repeat_density_growth_fit import density_rules
from repeat_native_growth_model import fundamental, issue

PANELS = ("seattle", "leiden", "vehicle")
KEYS = ["site", "acquisition", "line", "physical_group", "condition", "role"]


def wide(long):
    if set(long) != {*KEYS, "hour", "count"} or set(long.hour) != set(range(25)):
        raise ValueError("Unexpected count column or observation clock")
    if long.duplicated([*KEYS, "hour"]).any() or long[KEYS].isna().any().any():
        raise ValueError("Missing or repeated physical identifier")
    w = long.pivot(index=KEYS, columns="hour", values="count")
    if not np.isfinite(w).all().all() or (w < 0).any().any():
        raise ValueError("Incomplete receiving hourly trajectory")
    w.columns = [f"count{i}" for i in w.columns]
    w = w.reset_index()
    w["group_id"] = [
        json.dumps(list(k), separators=(",", ":"))
        for k in w[KEYS].itertuples(index=False, name=None)
    ]
    return w


def panel(w, fold):
    if fold == "vehicle":
        return w[w.site.eq("Leiden") & w.role.eq("vehicle")].reset_index(drop=True)
    return w[w.site.str.lower().eq(fold) & w.role.eq("primary")].reset_index(drop=True)


def shape(values, dates, lines, horizon):
    n = values.shape[1] - 1
    log = np.log2(values + 1)
    native = fundamental(values, dates, lines, horizon)
    # Features use only the last twelve measured hours and share the same dimensions
    # at early training clocks, including sample interval and actual forecast horizon.
    columns = [
        log[:, -1],
        log[:, 0],
        np.full(len(values), n),
        np.full(len(values), horizon),
    ]
    for frac in (0.25, 0.5, 0.75, 1):
        lag = max(1, round(frac * n))
        columns.append(horizon * (log[:, -1] - log[:, -lag - 1]) / lag)
    columns += [native[k] for k in sorted(native)]
    return np.column_stack(columns), native["empirical/recent_log"]


def shape_packet(counts, dates, lines):
    train, labels, priors, endpoints = [], [], [], []
    for horizon in (3, 6, 9, 12):
        # Repeated windows are explicitly local calibration on earlier measurements,
        # not treated as independent culture replicates in the site-level score.
        for cutoff in range(max(6, horizon), 25 - horizon, 3):
            prefix = counts[:, max(0, cutoff - 12) : cutoff + 1]
            x, prior = shape(prefix, dates, lines, horizon)
            train.append(x)
            labels.append(
                np.log2((counts[:, cutoff + horizon] + 1) / (counts[:, cutoff] + 1))
            )
            priors.append(prior)
            endpoints.extend([cutoff + horizon] * len(counts))
    test, prior = shape(counts[:, -13:], dates, lines, 12)
    return {
        "train_X": np.vstack(train),
        "train_y": np.concatenate(labels),
        "train_prior": np.concatenate(priors),
        "test_X": test,
        "test_prior": prior,
        "train_end": np.asarray(endpoints),
    }


def prepare(stage, source, historical, folds=PANELS):
    for sub in ("development", "features", "parts"):
        (stage / sub).mkdir(exist_ok=True, parents=True)
    w = wide(
        pd.read_csv(
            source / "early_counts.csv",
            dtype={k: str for k in KEYS},
            keep_default_na=False,
        )
    )
    w.to_csv(stage / "early_wells.csv", index=False)
    history = read_csv(historical)
    history = history[history.is_history].copy()
    if len(history) != 1275 or history.count72.isna().any():
        raise ValueError("Changed original historical development roster")
    features, numerical = [history], []
    for fold in folds:
        selected = panel(w, fold)
        if selected.empty:
            raise ValueError(f"No physical group for {fold}")
        observed = selected[[f"count{h}" for h in range(25)]].to_numpy(float)
        dates = selected.acquisition.to_numpy(str)
        lines = selected.line.to_numpy(str)
        answer, selection = issue(observed, dates, lines)
        selection["group_ids"] = selected.group_id.tolist()
        (stage / "development" / (fold + "_choices.json")).write_text(
            json.dumps(selection, indent=2) + "\n"
        )
        save_parts(stage / "parts" / (fold + "_hourly.npz"), selected.group_id, answer)
        np.savez_compressed(
            stage / "features" / (fold + "_hourly.npz"),
            source_row=selected.group_id.to_numpy(str),
            **shape_packet(observed, dates, lines),
        )
        # The earlier predictor expects five 12-h clocks. The observed 6-h spacing
        # deliberately transports the exact dimensionless 5-to-7 rule to a 12-h horizon.
        g = selected[KEYS + ["group_id"]].copy()
        g["site"] = "F30-" + fold
        g["plate"], g["well"], g["state"] = (
            g.acquisition,
            g.physical_group,
            "density-unreported",
        )
        g["drug"], g["dose"] = "untreated", 0.0
        g["physical_wells"], g["acquisitions"], g["sd48"] = 1, 1, 0.0
        g["is_history"], g["institution"], g["count72"] = False, "F30-" + fold, np.nan
        for i, clock in enumerate(CLOCKS):
            g[clock] = observed[:, 6 * i]
        model, _ = trajectories(g)
        g["kinetic"] = model["kinetic/shared_capacity_transient_peer"]
        for i, col in enumerate(feature_packet(g, model).T):
            g[f"f{i}"] = col
        features.append(g)
        numerical.append(pd.DataFrame(model).assign(group_id=g.group_id))
        comparisons = density_rules(g)
        comparisons.update(
            {
                "reliability/" + name: p
                for name, p in posterior_curvature(
                    g, np.log2(g[CLOCKS].to_numpy() + 1)
                ).items()
            }
        )
        comparisons.update(standard_curves(g[CLOCKS].to_numpy()))
        save_parts(stage / "parts" / (fold + "_old.npz"), g.group_id, comparisons)
    for name, tables in (("groups", features), ("numerical", numerical)):
        pd.concat(tables, ignore_index=True).to_csv(
            stage / "development" / (name + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    for fold in folds:
        packet(stage, fold, receiving_site="F30-" + fold)
        transfer_ablation(stage, fold)


def time_models(stage, engine, weights, folds=PANELS):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    torch.set_num_threads(2)
    cls = Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
    pipeline = cls.from_pretrained(
        str(weights), local_files_only=True, device_map="cpu", dtype=torch.float32
    )
    w = read_csv(stage / "early_wells.csv")
    for fold in folds:
        g = panel(w, fold)
        counts = g[[f"count{h}" for h in range(25)]].to_numpy(float)
        seasons = g.groupby(["acquisition", "line", "condition"]).indices
        baseline = np.log2(counts[:, -1] + 1)
        models = {}
        for step in (1, 6):
            for coupled in (True, False):
                units = (
                    list(seasons.values())
                    if coupled
                    else [np.array([i]) for i in range(len(counts))]
                )
                for scale in ("log", "count"):
                    c = (
                        counts[:, ::step]
                        if scale == "count"
                        else np.log2(counts[:, ::step] + 1)
                    )
                    forecast = pipeline.predict(
                        [c[i].astype("float32") for i in units],
                        prediction_length=12 // step,
                        batch_size=64,
                        cross_learning=False,
                    )
                    for statistic in ("median", "central_mean"):
                        indices = [
                            i
                            for i, q in enumerate(pipeline.quantiles)
                            if q == 0.5
                            or statistic == "central_mean"
                            and 0.1 <= q <= 0.9
                        ]
                        out = np.empty(len(counts))
                        for group, pred in zip(units, forecast, strict=True):
                            y = np.asarray(pred)[:, indices, -1].mean(axis=1)
                            out[group] = (
                                np.log2(np.maximum(y, 0) + 1) if scale == "count" else y
                            )
                        name = f"{engine}/{step}h/{'coupled' if coupled else 'individual'}/{scale}/{statistic}"
                        models[name] = out - baseline
        save_parts(stage / "parts" / f"{fold}_{engine}.npz", g.group_id, models)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("prepare", "public", "chronos2", "chronos3"))
    cli.add_argument("--source", type=Path)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--engines", nargs="+", default=["tabicl"])
    cli.add_argument("--modes", nargs="+", default=["full", "landmark", "hourly"])
    cli.add_argument(
        "--folds", nargs="+", choices=(*PANELS, "chapelhill"), default=PANELS
    )
    cli.add_argument("--workers", type=int, default=1)
    opts = cli.parse_args()
    if opts.action == "prepare":
        prepare(opts.stage, opts.source, opts.input, opts.folds)
    elif opts.action == "public":
        public(
            opts.stage,
            opts.engines,
            opts.folds,
            opts.workers,
            opts.modes,
            receiving_folds=(*PANELS, "chapelhill"),
        )
    else:
        time_models(opts.stage, opts.action, opts.input, opts.folds)
