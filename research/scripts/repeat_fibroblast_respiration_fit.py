"""Issue paired biological-sample and well-level respiratory forecasts on disjoint acquisitions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_models import booster, numerical
from repeat_fibroblast_respiration_model import (
    SITES,
    context_label,
    native_forecast,
    well_weights,
)
from repeat_turnover_sparse_predict import public

TASKS = (
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)


def median_groups(x, unit):
    keys, inverse = np.unique(unit, return_inverse=True)
    med = pd.DataFrame(x).groupby(inverse, sort=True).median().to_numpy()
    return med, keys, inverse


def history_features(f, units, basal, y, tr, q):
    # Each biological sample contributes once regardless of how many wells were seeded.
    # Training rows receive encodings made without their entire acquisition date.
    rows = f.iloc[tr][["date", "donor", "condition"]].copy()
    rows["context"] = [context_label(v) for v in rows.condition]
    rows["y"] = y[tr]
    rows["x"] = basal[tr]
    rows["group"] = units[tr]
    samples = rows.groupby("group", sort=True).agg(
        {
            "date": "first",
            "donor": "first",
            "context": "first",
            "x": "median",
            "y": "median",
        }
    )

    def get(ref, lookup):
        if ref.empty:
            raise ValueError("No independent physical date for response prior")
        rx = ref.x.to_numpy()
        ry = ref.y.to_numpy()
        good = abs(rx) > 1e-8
        level = np.median(ry)
        ratio = np.median(ry[good] / rx[good]) if good.any() else 0
        residual = ry - ratio * rx
        ctx = np.array([context_label(v) for v in lookup.condition])
        donor = lookup.donor.to_numpy()
        features = [np.full(len(lookup), level), np.full(len(lookup), ratio)]
        for base, target in (
            (ref.context.to_numpy(), ctx),
            (ref.donor.to_numpy(), donor),
            (
                (ref.donor + "/" + ref.context).to_numpy(),
                np.char.add(np.char.add(donor.astype(str), "/"), ctx.astype(str)),
            ),
        ):
            table = (
                pd.DataFrame({"k": base, "r": residual})
                .groupby("k")
                .r.agg(["median", "size"])
            )
            n = table["size"].reindex(target).fillna(0).to_numpy()
            offset = table["median"].reindex(target).fillna(0).to_numpy() * n / (n + 3)
            features.extend([offset, np.log1p(n)])
        return np.column_stack(features)

    early = np.empty((len(tr), 8))
    for day, idx in f.iloc[tr].groupby("date", sort=True).indices.items():
        early[idx] = get(samples[samples.date != day], f.iloc[tr[idx]])
    return early, get(samples, f.iloc[q])


def balanced_subset(f, idx, limit):
    if len(idx) <= limit:
        return np.arange(len(idx))
    t = f.iloc[idx][["well_id", "date", "donor"]].copy().reset_index(drop=True)
    t["hash"] = [hashlib.sha256(v.encode()).digest() for v in t.well_id]
    t = t.sort_values("hash")
    t["turn"] = t.groupby(["date", "donor"]).cumcount()
    return t.sort_values(["turn", "hash"]).index.to_numpy()[:limit]


def run(root, site, task, weight, *, estimate_calibration_error=True):
    base = root / "models"
    f = pd.read_csv(
        root / site / "early.csv",
        dtype={"date": str, "donor": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    with np.load(base / (site + "_features.npz")) as z:
        ids = z["ids"]
        unit = z["unit"]
        y = z["y"]
        train = np.flatnonzero(z["train"])
        query = np.flatnonzero(z["test"])
        if (
            not np.array_equal(ids, f.well_id)
            or set(unit[query]) & set(unit[train])
            or np.isfinite(y[query]).any()
        ):
            raise ValueError("Overlapping roles or changed measurements")
        ex = pd.DataFrame(z["early"], columns=z["names"])
        full = z["full"]
        anonymous = z["no_identity"]

    def issue(tr, qu, oof=False):
        if set(f.date.iloc[tr]) & set(f.date.iloc[qu]):
            raise ValueError("A held date supplied a training well")
        native, slope, raw_slope = native_forecast(f, ex, unit, y, tr, qu)
        h, k = history_features(f, unit, ex.center.to_numpy(), y, tr, qu)
        pub = task not in ("classical", "boosted")
        sel = balanced_subset(f, tr, 1536) if pub else np.arange(len(tr))
        well_w = well_weights(f.iloc[tr[sel]])
        adj = ex.deviation.to_numpy()[qu] * slope
        raw = (ex.basal - ex.center).to_numpy()[qu] * raw_slope
        pred = {}
        if task == "classical":
            pred.update({"native/" + n: v for n, v in native.items()})
        for key, d, ht, hq in (
            ("full", full, h, k),
            ("no_identity", anonymous, h[:, :4], k[:, :4]),
        ):
            if oof and key != "full":
                continue
            X = np.c_[d[tr], ht]
            Q = np.c_[d[qu], hq]
            group_X, known, _ = median_groups(X, unit[tr])
            group_Q, _, expand = median_groups(Q, unit[qu])
            group_y, keys, _ = median_groups(y[tr, None], unit[tr])
            if not np.array_equal(known, keys):
                raise ValueError("Ambiguous training samples")
            group_target = group_y[:, 0]
            direct_anchor = ht[:, 1] * ex.basal.to_numpy()[tr]
            query_anchor = hq[:, 1] * ex.basal.to_numpy()[qu]
            group_anchor = (
                group_X[:, ex.columns.get_loc("center")] * group_X[:, d.shape[1] + 1]
            )
            group_q_anchor = (
                group_Q[:, ex.columns.get_loc("center")] * group_Q[:, d.shape[1] + 1]
            )
            for kind, x1, y1, q1, w, b1, e1 in (
                (
                    "well",
                    X[sel],
                    y[tr[sel]],
                    Q,
                    well_w,
                    direct_anchor[sel],
                    query_anchor,
                ),
                (
                    "sample",
                    group_X,
                    group_target,
                    group_Q,
                    np.full(len(known), 1 / len(known)),
                    group_anchor,
                    group_q_anchor,
                ),
            ):
                if oof and (
                    (task == "kumo_large" and kind == "sample")
                    or (task == "tabicl" and kind == "well")
                    or task == "classical"
                ):
                    continue
                if task == "classical":
                    out = numerical(x1, y1, q1, b1, e1, w)
                elif task == "boosted":
                    out = booster(x1, y1, q1, b1, e1, w)
                else:
                    out = {
                        "direct/" + n: v
                        for n, v in public(x1, y1, q1, task, weight).items()
                    }
                    if not oof:
                        out.update(
                            {
                                "residual/" + n: v + e1
                                for n, v in public(
                                    x1, y1 - b1, q1, task, weight
                                ).items()
                            }
                        )
                for n, v in out.items():
                    tag = key + "/" + kind + "/" + n
                    if kind == "well":
                        pred[tag] = v
                    else:
                        v = v[expand]
                        pred[tag + "/group_only"] = v
                        pred[tag + "/well_adjusted"] = v + adj
                        pred[tag + "/raw_adjusted"] = v + raw
                        center = ex.center.to_numpy()[qu]
                        factor = np.divide(
                            ex.basal.to_numpy()[qu],
                            center,
                            out=np.ones(len(qu)),
                            where=abs(center) > 1e-6,
                        )
                        pred[tag + "/proportional"] = v * np.clip(factor, -10, 10)
        return pred

    bank = issue(train, query)
    oof = {}
    if estimate_calibration_error and task in ("classical", "tabicl", "kumo_large"):
        days = sorted(set(f.date.iloc[train]))
        blocks = np.array_split(np.array(days), 4)
        for days_in_fold in blocks:
            is_val = f.date.iloc[train].isin(days_in_fold).to_numpy()
            partial = issue(train[~is_val], train[is_val], True)
            for name, v in partial.items():
                oof.setdefault(name, np.full(len(train), np.nan))[is_val] = v
    names = sorted(bank)
    on = sorted(oof)
    values = np.column_stack([bank[n] for n in names])
    cross = np.column_stack([oof[n] for n in on]) if on else np.empty((len(train), 0))
    if not np.isfinite(values).all() or not np.isfinite(cross).all():
        raise ValueError("Missing respiratory forecast")
    np.savez_compressed(
        base / (site + "_" + task + ".npz"),
        ids=ids[query],
        names=np.array(names),
        values=values,
        train_ids=ids[train],
        oof_names=np.array(on, dtype=str),
        oof=cross,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    run(a.root, a.site, a.task, a.weights)
