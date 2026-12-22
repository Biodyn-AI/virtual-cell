"""Issue early-count RNA forecasts without opening a receiving gene's four-hour counts."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from repeat_rna_splicing_model import HALF_LIVES, chase, features, fractions

SITES = ("Utrecht", "Boston")
CLOCK_COLUMNS = [layer + str(h) for h in (0, 2) for layer in ("sl", "su", "ul", "uu")]


def assemble(tables):
    import pandas as pd
    from repeat_rna_splicing_source import calibration_gene

    blocks = []
    for site in SITES:
        frame = tables[site].copy()
        if frame.gene.duplicated().any() or not np.array_equal(
            frame.calibration, [calibration_gene(g) for g in frame.gene]
        ):
            raise ValueError("Duplicate or misassigned source gene")
        if frame.loc[~frame.calibration, ["sl4", "su4"]].notna().any().any():
            raise ValueError("Receiving gene has four-hour information")
        counts = frame[CLOCK_COLUMNS].to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1).any():
            raise ValueError("Invalid input counts")
        if (
            (counts[:, 0] + counts[:, 1] < 20) | (counts[:, 4] + counts[:, 5] < 20)
        ).any():
            raise ValueError("An ineligible gene was enrolled")
        frame["site"] = site
        blocks.append(frame)
    rows = pd.concat(blocks, ignore_index=True)
    total = rows.sl4 + rows.su4
    train, query = rows[rows.calibration & (total > 0)], rows[~rows.calibration]
    packet = {"train_y": (train.sl4 / (train.sl4 + train.su4)).to_numpy()}
    for key, group in (("train", train), ("query", query)):
        packet[key + "_counts"] = group[CLOCK_COLUMNS].to_numpy(np.int64)
        packet[key + "_genes"] = group.gene.to_numpy(str)
        packet[key + "_sites"] = group.site.to_numpy(str)
        packet[key + "_ids"] = (group.site + "/" + group.gene).to_numpy(str)
    if set(packet["train_genes"]) & set(packet["query_genes"]):
        raise ValueError("A receiving gene occurs in calibration")
    return packet


def conventional_estimators(train_size):
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        RandomForestRegressor,
        HistGradientBoostingRegressor,
    )
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def scaled(model):
        return make_pipeline(StandardScaler(), model)

    return {
        "linear": scaled(LinearRegression()),
        "ridge": scaled(Ridge(alpha=10)),
        "nearest": scaled(
            KNeighborsRegressor(
                n_neighbors=min(15, train_size), weights="distance", n_jobs=1
            )
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=4, random_state=53, n_jobs=1
        ),
        "forest": RandomForestRegressor(
            n_estimators=96, min_samples_leaf=4, random_state=53, n_jobs=1
        ),
        **{
            f"hist_{loss}": HistGradientBoostingRegressor(
                loss=loss,
                max_iter=160,
                max_leaf_nodes=15,
                min_samples_leaf=12,
                early_stopping=False,
                random_state=53,
            )
            for loss in ("absolute_error", "squared_error")
        },
    }


def boosted_estimators():
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "catboost": CatBoostRegressor(
            iterations=200,
            depth=5,
            thread_count=1,
            random_seed=53,
            verbose=False,
            allow_writing_files=False,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=170,
            max_depth=5,
            num_leaves=20,
            n_jobs=1,
            verbosity=-1,
            random_state=53,
        ),
        "xgboost": XGBRegressor(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.055,
            n_jobs=1,
            random_state=53,
        ),
    }


def design(packet, label):
    return features(packet[label + "_counts"], packet[label + "_sites"])


def train_conventional(packet, boosted=False):
    x, previous = design(packet, "train")
    q, baseline = design(packet, "query")
    out = {}
    y = packet["train_y"]
    for scale, target, offset in (
        ("direct", y, 0),
        ("one_pool_residual", y - previous, baseline),
    ):
        estimators = (
            boosted_estimators() if boosted else conventional_estimators(len(y))
        )
        for name, model in estimators.items():
            out[f"{scale}/{name}"] = np.clip(
                model.fit(x, target).predict(q) + offset, 0, 1
            )
    if boosted:
        return out
    _, s0 = fractions(packet["query_counts"][:, :4])
    _, s2 = fractions(packet["query_counts"][:, 4:])
    _, train_s2 = fractions(packet["train_counts"][:, 4:])
    sl, su = packet["query_counts"][:, 4:6].T
    out.update(
        {
            "simple/time_zero": s0,
            "simple/persistence": s2,
            "simple/raw_persistence": sl / (sl + su),
            "simple/linear_continuation": np.clip(2 * s2 - s0, 0, 1),
            "simple/exponential": baseline,
        }
    )
    for name in ("median", "shared_decay", "shrink_half"):
        out["simple/" + name] = np.empty(len(q))
    for site in SITES:
        tr, recv = packet["train_sites"] == site, packet["query_sites"] == site
        med = np.median(y[tr])
        shared = np.clip(np.median(y[tr] / train_s2[tr]), 0, 1)
        out["simple/median"][recv] = med
        out["simple/shared_decay"][recv] = shared * s2[recv]
        out["simple/shrink_half"][recv] = 0.5 * (s2[recv] + med)
    return out


def original_bytes(raw):
    # Load just the original two analytic functions. Their only global dependency
    # is numpy. Pin the entire upstream file, including the original equal-rate branch.
    if hashlib.sha256(raw).hexdigest() != DYNAMO_SHA256:
        raise ValueError("Published Dynamo source checksum differs")
    module = ast.parse(raw)
    module.body = [
        f
        for f in module.body
        if isinstance(f, ast.FunctionDef) and f.name in ("sol_u", "sol_s")
    ]
    namespace = {"np": np}
    exec(
        compile(module, "dynamo/dynamo/estimation/csc/utils_velocity.py", "exec"),
        namespace,
    )
    return namespace["sol_u"], namespace["sol_s"]


def published(packet, original_u, original_s):
    counts = packet["query_counts"]
    u0, s0 = fractions(counts[:, :4])
    rates = np.log(2) / HALF_LIVES
    u_amount_to_s = (counts[:, 2] + counts[:, 3] + 1) / (
        counts[:, 0] + counts[:, 1] + 1
    )
    methods = {}
    max_error = 0.0
    # Fit the physical rates from the two-hour observation. Each setting retains
    # its published time evolution. The same count model selects every grid point.
    for family in ("single_step", "two_step_balanced", "two_step_measured_pool"):
        best = np.full(len(counts), -np.inf)
        chosen = np.empty(len(counts))
        for b in rates:
            for g in rates:
                u2 = original_u(2, u0, 0.0, b)
                amount = (
                    np.zeros_like(u0)
                    if family == "single_step"
                    else u0
                    * (g / b if family == "two_step_balanced" else u_amount_to_s)
                )
                s2 = original_s(2, s0, amount, 0.0, b, g)
                s4 = original_s(4, s0, amount, 0.0, b, g)
                if family == "two_step_balanced":
                    max_error = max(
                        max_error, float(np.max(np.abs(s4 - chase(u0, s0, b, g, 4)[1])))
                    )
                probability = np.clip(np.column_stack([s2, u2]), 1e-12, 1 - 1e-12)
                log_likelihood = (
                    counts[:, [4, 6]] * np.log(probability)
                    + counts[:, [5, 7]] * np.log1p(-probability)
                ).sum(axis=1)
                better = log_likelihood > best
                chosen[better] = s4[better]
                best[better] = log_likelihood[better]
        methods["published/dynamo_" + family] = np.clip(chosen, 0, 1)
    if max_error > 1e-11:
        raise ValueError("The published and native balanced solutions disagree")
    return methods, {"maximum_fraction_solution_difference": max_error}


def write_packet(root):
    import pandas as pd
    from repeat_erk_pulse_source import digest
    from repeat_dry_mass_score import immutable

    registry = json.loads((root / "input_registry.json").read_text())
    tables = {}
    paths = {}
    for site in SITES:
        path = root / "inputs" / (site + ".csv.gz")
        if digest(path) != registry["sites"][site]["sha256"]:
            raise ValueError("Input source does not match the two-laboratory roster")
        tables[site] = pd.read_csv(path)
    packet = assemble(tables)
    prepared = {"physical_packet": packet}
    x, prev = design(packet, "train")
    q, _ = design(packet, "query")
    for scale, target in (
        ("direct", packet["train_y"]),
        ("residual", packet["train_y"] - prev),
    ):
        prepared[scale] = {"train_X": x, "test_X": q, "train_y": target}
    for name, payload in prepared.items():
        path = root / "inputs" / (name + ".npz")
        if path.exists():
            with np.load(path) as old:
                if set(old.files) != set(payload) or any(
                    not np.array_equal(old[k], v) for k, v in payload.items()
                ):
                    raise ValueError("Existing calibration packet differs")
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **payload)
        paths[name] = digest(path)
    immutable(
        root / "packet_registry.json",
        {
            "plan": registry["plan"],
            "input_registry": digest(root / "input_registry.json"),
            "packets": paths,
            "train": len(x),
            "receiving": len(q),
        },
    )


DYNAMO_SHA256 = "8950f9479772fa070818f9b9806253ad49008e8a2afd261a8e832cc6dc4bf0c1"

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write_packet(parser.parse_args().root)
