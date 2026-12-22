"""Issue cross-laboratory nuclear growth forecasts with equal early repeat information."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_growth_dose_time import estimate as dose_time
from repeat_growth_replicate import issue as early_rates
from repeat_growth_replicate import load_early
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth import features, model_bank, weights
from repeat_sparse_growth_archive import analog, issue, save
from repeat_sparse_growth_seal import KEYS, sha, weighted_mae

DEV = ("Ector", "Oregon", "Kraków")
CANDIDATES = (
    "gate_peer",
    "gate_accelerated",
    "accelerated_and_direct_tabicl",
    "accelerated_and_residual_tabdpt",
)
REPEATS = (
    "rate",
    "control",
    "repeat_runs",
    "technical_wells",
    "technical_sd",
    "technical_loss_fraction",
    "physical_loss_fraction",
    "has_vehicle",
    "peer_rate",
    "peer_vehicle_adjusted",
    "peer_blend",
    "empirical_shrink",
    "vehicle_gate",
    "repeat_sd",
    "vehicle_sem",
    "gate_rate",
    "gate_peer",
    "gate_reliability",
    "gate_accelerated",
    "gate_vehicle_adjusted",
    "additive",
)


def roster_id(values):
    return json.dumps(
        [str(v) for v in values[:-1]] + [float(values[-1])],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def combine(bank):
    bank["accelerated_and_direct_tabicl"] = (
        bank["gate_accelerated"] + bank["tabicl/direct/median"]
    ) / 2
    bank["accelerated_and_residual_tabdpt"] = (
        bank["gate_accelerated"] + bank["tabdpt/residual/median"]
    ) / 2


def panel(raw):
    cols = [*KEYS, "background"]
    if raw.empty:
        raise ValueError("Empty source projection")
    early = raw.drop(columns=["count72"], errors="ignore")
    repeats = early_rates(early)
    g = early.groupby(cols, as_index=False).agg(
        count24=("count24", "mean"),
        count48=("count48", "mean"),
        sd48=("count48", "std"),
        replicates=("well", "size"),
    )
    g = g.merge(repeats, on=cols, how="left", validate="one_to_one")
    if "count72" in raw:
        g = g.merge(
            raw.groupby(cols, as_index=False).count72.mean(),
            on=cols,
            validate="one_to_one",
        )
    else:
        g["count72"] = np.nan
    if g.duplicated(list(KEYS)).any() or g[list(REPEATS)].isna().any().any():
        raise ValueError("Ambiguous physical or missing replicate features")
    return g


def models_for_split(training, receiving):
    if "count72" in receiving:
        raise ValueError("72-hour field on masked receiving input")
    if set(training.site) & set(receiving.site):
        raise ValueError("Training and receiving laboratories overlap")
    t, q = panel(training), panel(receiving)
    f = pd.concat([t, q], ignore_index=True)
    in_query = np.arange(len(f)) >= len(t)
    in_train = ~in_query & f.dose.gt(0).to_numpy() & np.isfinite(f.count72)
    # Calculate vehicle features separately for each actually observed solvent or treatment background.
    contextual = f.copy()
    contextual["plate"] = f.plate.astype(str) + "|" + f.background.astype(str)
    z = features(contextual)
    native, _ = model_bank(z, contextual, in_train, in_query)
    time_curves, _, _ = dose_time(contextual.drop(columns="count72"))
    native.update({"dose_time/" + k: v[in_query] for k, v in time_curves.items()})
    for key in (
        "peer_rate",
        "peer_vehicle_adjusted",
        "peer_blend",
        "empirical_shrink",
        "gate_rate",
        "gate_peer",
        "gate_reliability",
        "gate_accelerated",
        "gate_vehicle_adjusted",
        "additive",
    ):
        native[key] = f[key].to_numpy()[in_query]
    # Only released outcomes from the other training labs may supply nearest historical analogues.
    retrospective = np.zeros((len(f), 5))
    distance = z["X"][:, [0, 1, 3, 4, 7]] / np.array([0.6, 0.6, 0.5, 0.6, 0.35])
    retrospective[in_query] = analog(f, distance, in_train, in_query)
    for site in t.site.unique():
        held = in_train & f.site.eq(site)
        if held.any():
            retrospective[held] = analog(f, distance, in_train & ~held, held)
    native["history_same_drug"] = retrospective[in_query, 2]
    selected = list(REPEATS)
    x = np.column_stack(
        [
            z["X"],
            f[selected].to_numpy(float),
            retrospective,
            np.log2(f.count48 + 1),
            np.log1p(f.replicates),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite early feature")
    ids = np.array(
        [roster_id(v) for v in q[list(KEYS)].itertuples(index=False, name=None)]
    )
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate dose groups")
    y = np.log2((f.count72 + 1) / (f.count48 + 1)).to_numpy()
    prior = f.gate_accelerated.to_numpy()
    feat = {
        "ids": ids,
        "train": x[in_train],
        "query": x[in_query],
        "target": y[in_train],
        "native_train": prior[in_train],
        "native_query": prior[in_query],
        "weights": weights(f[in_train]),
        "train_site": f.site[in_train].to_numpy(str),
        "y_query": np.full(len(q), np.nan),
        **{k: q[k].to_numpy(str) for k in (*KEYS[:-1], "background")},
        **{k: q[k].to_numpy(float) for k in ("count24", "count48", "dose")},
    }
    return ids, feat, native


def history(root, old_source):
    old = load_early(old_source / "late_nuclear_counts.csv")
    ector = load_early(root / "development/ector_historical_physical.csv.gz")
    required = [
        *KEYS,
        "background",
        "acquisition",
        "well",
        "count24",
        "count48",
        "count72",
    ]
    return pd.concat([old[required], ector[required]], ignore_index=True)


def prepare(root, old_source, new_source, fold):
    raw = history(root, old_source)
    if fold == "external":
        query = load_early(new_source / "early_nuclear_counts.csv")
        if set(query.site) != {"Penn", "Nyman"}:
            raise ValueError("Both primary labs required")
        old = raw
    else:
        query = raw[raw.site == fold].drop(columns="count72")
        old = raw[raw.site != fold]
    ids, feat, bank = models_for_split(old, query)
    if fold != "external":
        truth = (
            raw[raw.site == fold]
            .groupby(list(KEYS), as_index=False)[["count48", "count72"]]
            .mean()
        )
        lookup = {
            roster_id(v[:5]): np.log2((v[6] + 1) / (v[5] + 1))
            for v in truth.itertuples(index=False, name=None)
        }
        feat["y_query"] = np.array([lookup[k] for k in ids])
    else:
        from repeat_sparse_growth_predict import predict

        legacy = (
            old_source.parent / "2026-12-07-repeat-sparse-growth/development.csv.gz"
        )
        issued = predict(query, pd.read_csv(legacy))
        old_by_id = {
            roster_id(v[:5]): v[5]
            for v in issued[[*KEYS, "forecast_log2_change"]].itertuples(
                index=False, name=None
            )
        }
        bank["frozen_original_kinetics_and_direct_ridge"] = np.array(
            [old_by_id[k] for k in ids]
        )
    dest = root / "features"
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / (fold + ".npz")
    if f.exists():
        with np.load(f) as z:
            if set(z.files) != set(feat) or any(
                not np.array_equal(z[k], v, equal_nan=v.dtype.kind in "fc")
                for k, v in feat.items()
            ):
                raise ValueError("Prepared inputs changed; new revision required")
    else:
        np.savez_compressed(f, **feat)
    save(root, fold, "native", ids, bank)


def nomination(root):
    ratios = {k: {} for k in CANDIDATES}
    all_scores = {}
    checks = {}
    for site in DEV:
        p = root / "features" / f"{site}.npz"
        checks[str(p.relative_to(root))] = sha(p)
        with np.load(p) as q:
            keys = {k: q[k] for k in ("ids", "y_query", "plate", "drug", "dose")}
        bank = {}
        for stage in ("native", "tabicl", "tabdpt"):
            f = root / "parts" / f"{site}_{stage}.npz"
            checks[str(f.relative_to(root))] = sha(f)
            with np.load(f) as z:
                if not np.array_equal(keys["ids"], z["ids"]):
                    raise ValueError("Development order changed")
                bank.update(zip(z["names"].tolist(), z["values"].T, strict=True))
        combine(bank)
        eligible = (keys["dose"] > 0) & np.isfinite(keys["y_query"])
        all_scores[site] = {}
        for plate in np.unique(keys["plate"][eligible]):
            take = eligible & (keys["plate"] == plate)
            loss = abs(
                np.stack(list(bank.values()), 1)[take] - keys["y_query"][take, None]
            )
            vals = weighted_mae(loss, keys["plate"][take], keys["drug"][take])
            all_scores[site][str(plate)] = dict(zip(bank, vals.tolist()))
        for name in CANDIDATES:
            ratios[name][site] = float(
                np.mean(
                    [
                        v[name] / max(v["previous_rate"], 1e-8)
                        for v in all_scores[site].values()
                    ]
                )
            )
    nominee = min(CANDIDATES, key=lambda k: (max(ratios[k].values()), k))
    save_immutable(
        root / "nomination.json",
        {
            "nominee": nominee,
            "ratios": ratios,
            "per_acquisition_mae": all_scores,
            "sha256": checks,
        },
    )
    print(nominee)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fold")
    p.add_argument("stage")
    p.add_argument("--old-source", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.root, a.old_source, a.source, a.fold)
    elif a.stage == "nominate":
        nomination(a.root)
    else:
        issue(a.root, a.fold, a.stage, a.weights)
