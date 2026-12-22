"""Transfer the frozen growth predictors to individual untreated, density-seeded wells."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_dense_growth import CLOCKS, feature_packet, trajectories
from repeat_dense_growth_ablate import issue as ablations
from repeat_dense_growth_fit import packet, read_csv, save_parts
from repeat_dense_growth_local_ablation import split_landmark
from repeat_dense_growth_reliability import posterior_curvature
from repeat_dense_growth_run import public
from repeat_dense_growth_trajectory import standard_curves

SITES = {"austin": "Austin-Allee", "sartorius": "Sartorius-LIVECell"}


def density_rules(frame):
    observed = frame[CLOCKS].to_numpy(float)
    log = np.log2(observed + 1)
    day = log[:, -1] - log[:, -3]
    rules = {
        name: np.zeros(len(frame))
        for name in (
            "same_seed_mean",
            "same_seed_median",
            "shrunken_seed",
            "nearest_initial",
            "percapita_constant",
            "percapita_logistic",
            "allee_net_drift",
        )
    }
    for _, indices in frame.groupby(
        ["site", "plate", "line"], sort=False
    ).indices.items():
        ix = np.asarray(indices)
        local = log[ix, 0]
        for j, index in enumerate(ix):
            peers = ix[
                (frame.state.to_numpy()[ix] == frame.state.iloc[index]) & (ix != index)
            ]
            same = day[peers] if len(peers) else day[[index]]
            mean, median = float(np.mean(same)), float(np.median(same))
            rules["same_seed_mean"][index] = mean
            rules["same_seed_median"][index] = median
            rules["shrunken_seed"][index] = (median + day[index]) / 2
            neighbor = np.argsort(abs(local - local[j]), kind="stable")
            neighbor = ix[neighbor[neighbor != j][:7]]
            rules["nearest_initial"][index] = (
                np.median(day[neighbor]) if len(neighbor) else day[index]
            )
        # Fit 12-hour rate laws on actual consecutive early pairs. The Allee drift
        # models a net absolute change proportional to (N-A); its stochastic noise is unmodeled.
        n = observed[ix]
        start, end = n[:, :-1].ravel(), n[:, 1:].ravel()
        growth = np.log2((end + 1) / (start + 1))
        scale = max(float(np.median(start)), 1.0)
        for key, target in (
            ("percapita_logistic", growth),
            ("allee_net_drift", (end - start) / scale),
        ):
            design = np.column_stack((np.ones(len(start)), start / scale))
            coef = np.linalg.solve(
                design.T @ design + np.diag([1e-8, 1.0]), design.T @ target
            )
            predicted = n[:, -1].copy()
            for step in range(2):
                drift = coef[0] + coef[1] * predicted / scale
                if key == "percapita_logistic":
                    predicted = np.maximum(
                        0, (predicted + 1) * np.exp2(np.clip(drift, -3, 3)) - 1
                    )
                else:
                    predicted = np.maximum(0, predicted + drift * scale)
            rules[key][ix] = np.log2((predicted + 1) / (n[:, -1] + 1))
        rules["percapita_constant"][ix] = 2 * np.mean(growth)
    return {"density/" + key: values for key, values in rules.items()}


def prepare(stage, historical_groups):
    g = read_csv(stage / "early_physical.csv")
    if (
        "count72" in g
        or set(g.site) != set(SITES.values())
        or g.group_id.duplicated().any()
    ):
        raise ValueError("Invalid receiving roster")
    history = read_csv(historical_groups)
    history = history[history.is_history].copy()
    if len(history) != 1275 or history.count72.isna().any():
        raise ValueError("Original historical training changed")
    features, numerical = [history], []
    for fold, site in SITES.items():
        w = g[g.site.eq(site)].reset_index(drop=True).copy()
        w["physical_wells"], w["acquisitions"], w["sd48"] = 1, 1, 0.0
        w["is_history"], w["institution"], w["count72"] = False, site, np.nan
        rules, _ = trajectories(w)
        w["kinetic"] = rules["kinetic/shared_capacity_transient_peer"]
        z = feature_packet(w, rules)
        for j, v in enumerate(z.T):
            w[f"f{j}"] = v
        features.append(w)
        numerical.append(pd.DataFrame(rules).assign(group_id=w.group_id))
        custom = density_rules(w)
        custom.update(
            {
                "reliability/" + name: p
                for name, p in posterior_curvature(
                    w, np.log2(w[CLOCKS].to_numpy() + 1)
                ).items()
            }
        )
        save_parts(stage / "parts" / (fold + "_density.npz"), w.group_id, custom)
    for name, tables in (("groups", features), ("numerical", numerical)):
        pd.concat(tables, ignore_index=True).to_csv(
            stage / "development" / (name + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )


def packets(stage, fold):
    packet(stage, fold, receiving_site=SITES[fold])
    ablations(stage, fold)
    features = stage / "features"
    with (
        np.load(features / (fold + "_full.npz")) as full,
        np.load(features / (fold + "_landmark.npz")) as landmark,
    ):
        split = split_landmark(dict(landmark), len(full["train_y"]))
    for variant, arrays in zip(("landmark_history", "landmark_local"), split):
        np.savez_compressed(features / f"{fold}_{variant}.npz", **arrays)


def standard(stage):
    g = read_csv(stage / "early_physical.csv")
    for fold, site in SITES.items():
        w = g[g.site.eq(site)].reset_index(drop=True)
        out = stage / "parts" / (fold + "_trajectory.npz")
        if not out.exists():
            save_parts(out, w.group_id, standard_curves(w[CLOCKS].to_numpy()))


def legacy(stage, history):
    from repeat_sparse_growth_predict import predict as sparse
    from predict_repeated_nuclear_growth import predict as repeated

    reg = read_csv(stage / "early_physical.csv")
    reference = read_csv(history)
    for fold, site in SITES.items():
        w = reg[reg.site.eq(site)].reset_index(drop=True)
        results = {}
        for scope in ("individual_well", "plate_and_density"):
            obs = w[
                [
                    "site",
                    "line",
                    "plate",
                    "drug",
                    "dose",
                    "acquisition",
                    "well",
                    "count24",
                    "count48",
                ]
            ].copy()
            # The older models predict an aggregate. Make their target explicit: one
            # well, or one physical plate and seeded population with an identical rate per well.
            obs["plate"] = (
                w.group_id if scope == "individual_well" else w.plate + "|" + w.state
            )
            for key, predicted in (
                ("f20", sparse(obs, reference)),
                ("f21", repeated(obs.assign(background=w.state))),
            ):
                rates = predicted.set_index(
                    "plate", verify_integrity=True
                ).forecast_log2_change
                results[f"legacy/{key}/{scope}"] = obs.plate.map(rates).to_numpy()
        save_parts(stage / "parts" / (fold + "_legacy.npz"), w.group_id, results)


def time_models(stage, engine, weights):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline
    from repeat_dense_growth_external import chronos

    torch.set_num_threads(2)
    cls = Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
    pipeline = cls.from_pretrained(
        str(weights), local_files_only=True, device_map="cpu", dtype=torch.float32
    )
    g = read_csv(stage / "early_physical.csv")
    for fold, site in SITES.items():
        w = g[g.site.eq(site)].reset_index(drop=True)
        out = stage / "parts" / (fold + "_" + engine + ".npz")
        if not out.exists():
            bank = {
                f"{engine}/{k}": v
                for short in (True, False)
                for k, v in chronos(pipeline, w, short).items()
            }
            save_parts(out, w.group_id, bank)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument(
        "action",
        choices=(
            "prepare",
            "packet",
            "trajectory",
            "legacy",
            "chronos2",
            "chronos3",
            "public",
        ),
    )
    cli.add_argument("--input", type=Path)
    cli.add_argument("--fold", choices=SITES)
    cli.add_argument("--engines", nargs="+", default=["tabicl"])
    cli.add_argument("--modes", nargs="+", default=["full", "landmark"])
    cli.add_argument("--workers", type=int, default=1)
    c = cli.parse_args()
    if c.action == "prepare":
        prepare(c.stage, c.input)
    elif c.action == "packet":
        packets(c.stage, c.fold)
    elif c.action == "trajectory":
        standard(c.stage)
    elif c.action == "legacy":
        legacy(c.stage, c.input)
    elif c.action == "public":
        public(
            c.stage,
            c.engines,
            [c.fold] if c.fold else SITES,
            c.workers,
            c.modes,
            receiving_folds=SITES,
        )
    else:
        time_models(c.stage, c.action, c.input)
