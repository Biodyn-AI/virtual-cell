"""Freeze identical three-panel method fields and score date-clustered comparisons."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_native_growth_fit import KEYS, PANELS, panel

NOMINEE = "hourly/adaptive/capacity_plus_calibrated_drift"
TAIL = 0.05 / (30 * 31 * 2)
ENGINES = ("classical", "tabicl", "kumo_large", "tabdpt", "boosted")
MODES = ("full", "landmark", "hourly", "matched")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def content(path, value):
    body = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != body:
        raise ValueError(f"Existing frozen record differs at {path}")
    if not path.exists():
        path.write_bytes(body)


def needed(fold):
    return [
        f"{fold}_{n}.npz"
        for n in (
            "hourly",
            "native",
            "old",
            "treatment",
            "chronos2",
            "chronos3",
            "matched",
        )
    ] + [f"{fold}_{m}_{e}.npz" for m, e in itertools.product(MODES, ENGINES)]


def seal(stage, source, folds=PANELS, source_reader="repeat_native_growth_source.py"):
    g = pd.read_csv(stage / "early_wells.csv", dtype={k: str for k in KEYS})
    record = json.loads((source / "early_sources.json").read_text())
    if record["counts_sha256"] != digest(source / "early_counts.csv") or record[
        "hours"
    ] != list(range(25)):
        raise ValueError("Blinded source or actual clocks have changed")
    roster = pd.Index(g.group_id)
    methods, sources = {}, []
    if not roster.is_unique:
        raise ValueError("Duplicated receiving group identifier")
    for fold in folds:
        f = panel(g, fold)
        ids = f.group_id.to_numpy(str)
        index = roster.get_indexer(ids)
        local = {}
        for file in needed(fold):
            p = stage / "parts" / file
            sources.append(p)
            with np.load(p) as z:
                returned = pd.Index(z["ids"])
                ix = returned.get_indexer(ids)
                if (
                    (ix < 0).any()
                    or not returned.is_unique
                    or len(returned) != len(ids)
                ):
                    raise ValueError(f"Incorrect physical roster in {file}")
                suffix = p.stem.removeprefix(fold + "_")
                prefix = (
                    "hourly/"
                    if suffix == "hourly"
                    else (
                        suffix.split("_")[0] + "/"
                        if any(suffix.startswith(s + "_") for s in MODES)
                        else ""
                    )
                )
                for name, vector in zip(z["names"], z["values"][ix].T, strict=True):
                    key = prefix + str(name)
                    if key in local or not np.isfinite(vector).all():
                        raise ValueError(f"Invalid issued method {file}/{key}")
                    local[key] = vector
        # Apply the two previously registered recipes to the five equally spaced inputs.
        original = (
            local["full/tabicl/residual/median"]
            + local["landmark/tabicl/direct/median"]
        ) / 2
        local["transfer/f23_f28_fusion"] = (
            0.75 * local["kinetic/capacity_drug_transient"] + 0.25 * original
        )
        if methods and set(local) != set(methods):
            raise ValueError("Sites did not receive the same complete competitor field")
        for key, vector in local.items():
            methods.setdefault(key, np.full(len(g), np.nan))[index] = vector
    names = sorted(methods)
    if NOMINEE not in methods or "reliability/group/0.25" not in methods:
        raise ValueError("Nominated or previously nominated predictor missing")
    minimum = -np.log2(g.count24.to_numpy(float) + 1)
    values = np.maximum(np.stack([methods[k] for k in names]), minimum)
    counts = np.maximum(0, (g.count24.to_numpy() + 1) * np.exp2(values) - 1)
    arrays = {
        "group_id": g.group_id.to_numpy(str),
        "names": np.array(names),
        "values": values,
        "counts": counts,
    }
    forecasts = stage / "forecasts.npz"
    if forecasts.exists():
        with np.load(forecasts) as z:
            if any(not np.array_equal(z[k], v) for k, v in arrays.items()):
                raise ValueError("A previously issued forecast changed")
    else:
        np.savez_compressed(forecasts, **arrays)
    if not (stage / "frozen_code" / source_reader).exists():
        raise ValueError("Missing portable source projection")
    sources.extend(
        [
            forecasts,
            stage / "frozen_plan.md",
            stage / "early_wells.csv",
            stage / "public_model_provenance.json",
            stage / "development/groups.csv.gz",
        ]
    )
    for name in ("plan.md", "choice.json", "observed.csv.gz", "reference.npz"):
        sources.append(stage / "matched_history" / name)
    matched_nominee = json.loads((stage / "matched_history/choice.json").read_text())[
        "winner"
    ]
    if matched_nominee not in methods:
        raise ValueError("The historically selected true-clock predictor is absent")
    sources.extend(sorted((stage / "frozen_code").glob("*.py")))
    sources.extend(sorted((stage / "development").glob("*_choices.json")))
    sources.extend(sorted((stage / "features").glob("*.npz")))
    frozen = {
        "nominee": NOMINEE,
        "historical_nominee": matched_nominee,
        "groups": len(g),
        "methods": len(names),
        "per_site_tail": TAIL,
        "early_sources": digest(source / "early_sources.json"),
        "early_counts": digest(source / "early_counts.csv"),
        "files": {str(p.relative_to(stage)): digest(p) for p in sources},
    }
    content(stage / "joint_numeric_seal.json", frozen)


def verify(stage, source):
    seal_record = json.loads((stage / "joint_numeric_seal.json").read_text())
    if seal_record["early_sources"] != digest(
        source / "early_sources.json"
    ) or seal_record["early_counts"] != digest(source / "early_counts.csv"):
        raise ValueError("Current physical source does not match the joint seal")
    for name, expected in seal_record["files"].items():
        if digest(stage / name) != expected:
            raise ValueError(f"Joint numerical seal mismatch at {name}")
    return seal_record


def date_margins(losses, dates, nominee):
    values = []
    physical = np.unique(dates)
    others = np.arange(losses.shape[1]) != nominee
    slices = [np.flatnonzero(dates == code) for code in physical]
    for draw in itertools.product(range(len(physical)), repeat=len(physical)):
        loss = losses[np.concatenate([slices[i] for i in draw])].mean(axis=0)
        values.append(loss[others].min() - loss[nominee])
    return np.array(values)


def score_panel(truth, forecasts, names, dates, nominee=NOMINEE, tail=TAIL):
    loss = np.abs(forecasts - truth[:, None])
    j = names.index(nominee)
    mae = loss.mean(axis=0)
    by_date = {k: loss[dates == k].mean(axis=0) for k in np.unique(dates)}
    draws = date_margins(loss, dates, j)
    rivals = [i for i in range(len(names)) if i != j]
    lo, lower95, upper95 = np.quantile(
        draws, (tail, 0.025, 0.975), method="inverted_cdf"
    )
    best = min(rivals, key=lambda x: mae[x])
    return {
        "groups": len(truth),
        "dates": {k: int((dates == k).sum()) for k in by_date},
        "nominee": nominee,
        "mae": float(mae[j]),
        "rank": 1 + int((mae < mae[j] - 1e-12).sum()),
        "strongest_other": names[best],
        "strongest_other_mae": float(mae[best]),
        "point_gain": float(mae[best] - mae[j]),
        "success": bool(lo > 1e-12),
        "all_others": {
            "adjusted_lower": float(lo),
            "lower95": float(lower95),
            "upper95": float(upper95),
            "ordered_draws": draws.tolist(),
        },
        "ranking": [
            {
                "name": names[i],
                "mae": float(mae[i]),
                "equal_date_mae": float(np.mean([v[i] for v in by_date.values()])),
                "mae_by_date": {k: float(v[i]) for k, v in by_date.items()},
            }
            for i in np.argsort(mae, kind="stable")
        ],
    }


def score(stage, source):
    record = verify(stage, source)
    g = pd.read_csv(stage / "early_wells.csv", dtype={k: str for k in KEYS})
    late = pd.read_csv(source / "late_counts.csv", dtype={k: str for k in KEYS})
    if (
        set(late.hour) != {36}
        or digest(source / "late_counts.csv")
        != json.loads((source / "late_sources.json").read_text())["counts_sha256"]
    ):
        raise ValueError("Incorrect physical late projection or endpoint clock")
    joined = g.merge(
        late[KEYS + ["count"]],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Lost or added receiving cases at release")
    output = {
        "joint_sha256": digest(stage / "joint_numeric_seal.json"),
        "late_sha256": digest(source / "late_counts.csv"),
        "methods": record["methods"],
        "panels": {},
    }
    with np.load(stage / "forecasts.npz") as bank:
        ix = pd.Index(bank["group_id"])
        names = bank["names"].tolist()
        for fold in PANELS:
            sub = panel(joined, fold)
            rows = ix.get_indexer(sub.group_id)
            dates = sub.acquisition.to_numpy(str)
            observed = sub["count"].to_numpy(float)
            count24 = sub.count24.to_numpy()
            delta = np.log2((observed + 1) / (count24 + 1))
            output["panels"][fold] = paired = {}
            for name, truth, key in (
                ("log2", delta, "values"),
                ("count", observed, "counts"),
            ):
                forecasts = bank[key][:, rows].T
                # Preserve the original assay and score both prospectively specified
                # nominees against the complete bank of true-clock historical rivals.
                original = [
                    i
                    for i, k in enumerate(names)
                    if not k.startswith(("historical/", "matched/"))
                ]
                paired[name] = score_panel(
                    truth, forecasts, names, dates, tail=TAIL / 2
                )
                paired.setdefault("original_field", {})[name] = score_panel(
                    truth, forecasts[:, original], [names[i] for i in original], dates
                )
                paired.setdefault("historical_nominee", {})[name] = score_panel(
                    truth,
                    forecasts,
                    names,
                    dates,
                    record["historical_nominee"],
                    tail=TAIL / 2,
                )
            falling = (count24 > 0) & (observed <= count24 / 2)
            predicted = (count24 > 0) & (
                bank["counts"][names.index(NOMINEE), rows] <= count24 / 2
            )
            paired["halvings"] = {
                "observed": int(falling.sum()),
                "predicted": int(predicted.sum()),
                "true_positive": int((falling & predicted).sum()),
            }
    output["primary_repeated_superiority"] = all(
        output["panels"][p]["log2"]["success"] for p in ("seattle", "leiden")
    )
    output["historical_repeated_superiority"] = all(
        output["panels"][p]["historical_nominee"]["log2"]["success"]
        for p in ("seattle", "leiden")
    )
    content(stage / "scores.json", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("action", choices=("seal", "verify", "score"))
    opts = cli.parse_args()
    {"seal": seal, "verify": verify, "score": score}[opts.action](
        opts.stage, opts.source
    )
