"""Learn the historical 24-to-36-hour count correction with entire laboratories held out."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth_fit import read_csv, save_parts
from repeat_native_growth_fit import KEYS, PANELS, panel

CLOCKS = ["count0", "count12", "count24"]
PARAMETERS = tuple(
    itertools.product((0.03, 0.06, 0.12, 0.24, 0.48), (0.0, 0.25, 0.5, 1.0))
)


def features(counts, dates, lines):
    raw = np.asarray(counts, float)
    if (
        raw.ndim != 2
        or raw.shape[1] != 3
        or not np.isfinite(raw).all()
        or (raw < 0).any()
    ):
        raise ValueError("Three nonnegative observed 12-hour counts are required")
    x = np.log2(raw + 1)
    first, last = np.diff(x, axis=1).T
    mean = (first + last) / 2
    recent_peer, broad_peer = np.empty(len(raw)), np.empty(len(raw))
    dates, lines = np.asarray(dates), np.asarray(lines)
    for i, (date, line) in enumerate(zip(dates, lines, strict=True)):
        other = np.arange(len(raw)) != i
        local = other & (dates == date) & (lines == line)
        broad = other & (lines == line)
        if not local.any():
            local = broad
        recent_peer[i] = np.median(last[local]) if local.any() else mean[i]
        broad_peer[i] = np.median(mean[broad]) if broad.any() else mean[i]
    var = (1 / (raw[:, 1] + 1) + 1 / (raw[:, 2] + 1)) / np.log(2) ** 2
    return np.column_stack(
        (
            last,
            first,
            mean,
            recent_peer,
            broad_peer,
            var,
            x[:, 2],
            last - first,
            x[:, 0],
            x[:, 1],
            last - recent_peer,
            first - broad_peer,
        )
    )


def denoised(x, tau):
    # Poisson counting variance is a forecast prior, not an assertion that the
    # imaging detector or all underlying biological birth/death events are Poisson.
    own = tau**2 / (tau**2 + x[:, 5])
    return own * x[:, 0] + (1 - own) * (x[:, 2] + x[:, 3] + x[:, 4]) / 3


def estimate(train, y, institutions, query, tau, fraction):
    prior = denoised(query, tau)
    if not fraction:
        return prior
    residual = y - denoised(train, tau)
    fields = [0, 1, 6, 7]
    norm = np.maximum(
        0.15,
        np.quantile(train[:, fields], 0.75, axis=0)
        - np.quantile(train[:, fields], 0.25, axis=0),
    )
    corrections = []
    for site in np.unique(institutions):
        idx = np.flatnonzero(institutions == site)
        distances = (
            ((query[:, None, fields] - train[idx][:, fields][None]) / norm) ** 2
        ).sum(axis=2)
        selected = np.argsort(distances, axis=1, kind="stable")[:, : min(11, len(idx))]
        corrections.append(np.median(residual[idx][selected], axis=1))
    return prior + fraction * np.median(corrections, axis=0)


def archive(dense, density):
    previous = read_csv(dense / "development/groups.csv.gz")
    previous = previous.loc[
        previous.dose.eq(0)
        & previous.drug.isin(["No drug", "vehicle", "DMSO", "Control"])
    ].copy()
    old = read_csv(density / "early_physical.csv")
    merged = pd.concat([previous, old], ignore_index=True)
    merged["study"] = merged.site.replace(
        {"Boston dose objects": "Boston", "Boston repeat objects": "Boston"}
    )
    for c in ["plate", "line", "state"]:
        merged[c] = merged[c].fillna("").astype(str)
    columns = ["study", "site", "group_id", "plate", "line", "drug", *CLOCKS, "count36"]
    if merged.group_id.duplicated().any() or merged[columns].isna().any().any():
        raise ValueError("Historical groups must be unique and fully measured")
    return merged[columns].copy()


def keys(tau, fraction):
    return f"historical/shot_noise_{tau:g}_bias_{fraction:g}"


def develop(stage, dense, density):
    h = archive(dense, density)
    f = stage / "matched_history"
    f.mkdir(exist_ok=True, parents=True)
    h.to_csv(
        f / "observed.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    sites = h.study.to_numpy(str)
    inputs = np.empty((len(h), 12))
    for study, sub in h.groupby("study", sort=False):
        inputs[sub.index] = features(sub[CLOCKS], sub.plate, sub.line)
    y = np.log2((h.count36.to_numpy() + 1) / (h.count24.to_numpy() + 1))
    errors = {}
    for tau, fraction in PARAMETERS:
        groups = {}
        for study in np.unique(sites):
            held = sites == study
            out = estimate(
                inputs[~held], y[~held], sites[~held], inputs[held], tau, fraction
            )
            groups[study] = float(np.mean(np.abs(out - y[held])))
        errors[keys(tau, fraction)] = {
            "tau": tau,
            "fraction": fraction,
            "mae_by_institution": groups,
            "mean_institution_mae": float(np.mean(list(groups.values()))),
        }
    winner = min(errors, key=lambda k: errors[k]["mean_institution_mae"])
    record = {
        "winner": winner,
        "parameters": errors[winner],
        "historical_cases": h.study.value_counts().to_dict(),
        "compared": errors,
    }
    (f / "choice.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(
        f / "reference.npz", X=inputs, y=y, site=sites, ids=h.group_id.to_numpy(str)
    )


def project(stage, folds=PANELS):
    root = stage / "matched_history"
    w = pd.read_csv(stage / "early_wells.csv", dtype={k: str for k in KEYS})
    with np.load(root / "reference.npz") as bank:
        x, y, sites = bank["X"], bank["y"], bank["site"]
    for fold in folds:
        q = panel(w, fold)
        a = features(q[CLOCKS], q.acquisition, q.line)
        candidates = {
            keys(tau, frac): estimate(x, y, sites, a, tau, frac)
            for tau, frac in PARAMETERS
        }
        save_parts(stage / "parts" / f"{fold}_matched.npz", q.group_id, candidates)
        np.savez_compressed(
            stage / "features" / f"{fold}_matched.npz",
            train_X=x,
            train_y=y,
            test_X=a,
            train_prior=x[:, 2],
            test_prior=a[:, 2],
            source_row=q.group_id.to_numpy(str),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("develop", "project"))
    cli.add_argument("--dense", type=Path)
    cli.add_argument("--density", type=Path)
    cli.add_argument(
        "--folds", nargs="+", choices=(*PANELS, "chapelhill"), default=PANELS
    )
    o = cli.parse_args()
    if o.action == "develop":
        develop(o.stage, o.dense, o.density)
    else:
        project(o.stage, o.folds)
