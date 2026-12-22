"""Give empirical volume forecasters the same historical thermal and ionic calibrations."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_volume_models import FIELDS, MEDIA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def thermal_windows(frame):
    records = []
    for _, series in frame.groupby("series", sort=False):
        for a, b, c in itertools.combinations(
            series.sort_values("day").itertuples(), 3
        ):
            previous, horizon = b.day - a.day, c.day - b.day
            if not (
                4 <= previous <= 10.1
                and 4 <= horizon <= 10.1
                and abs(previous - horizon) <= 2.1
            ):
                continue
            row = {
                "site": a.site,
                "id": a.series,
                "donor": a.donor,
                "medium": a.medium,
                "temperature": a.temperature,
                "day1": a.day,
                "day2": b.day,
                "day3": c.day,
                "target": c.mcv,
                "na_early": (b.sodium - a.sodium) / previous,
                "k_early": (b.potassium - a.potassium) / previous,
                "na_late": (c.sodium - b.sodium) / horizon,
                "k_late": (c.potassium - b.potassium) / horizon,
            }
            for k in FIELDS:
                row[k + "1"], row[k + "2"] = getattr(a, k), getattr(b, k)
            records.append(row)
    return pd.DataFrame(records)


def transferred_ions(history, queries):
    """Estimate early-ion rate from other historical donors with comparable early measurements."""
    measured = history.dropna(subset=["na_early", "k_early"]).reset_index(drop=True)
    spec = ["temperature", "day1", "day2", "mcv1", "mcv2", "mchc1", "hct1"]
    ref = measured[spec].to_numpy(float)
    q = queries[spec].to_numpy(float)
    spread = np.std(ref, axis=0)
    spread[spread < 1e-8] = 1
    ions = measured[["na_early", "k_early"]].to_numpy(float)
    available = measured.donor.to_numpy()
    values = []
    for patient, row in zip(queries.donor, q, strict=True):
        others = np.flatnonzero(available != patient)
        if not len(others):
            raise ValueError("No independent historical ion reference")
        dist = np.linalg.norm((ref[others] - row) / spread, axis=1)
        order = np.argsort(dist, kind="stable")[:5]
        weights = 1 / np.maximum(dist[order], 0.05)
        values.append(np.average(ions[others[order]], axis=0, weights=weights))
    return np.asarray(values)


def base_features(frame):
    delta = np.asarray(frame.day2 - frame.day1)
    cols = [
        np.asarray(frame.temperature),
        np.asarray(frame.day1),
        delta,
        np.asarray(frame.day3 - frame.day2),
    ]
    for k in FIELDS:
        first, last = frame[k + "1"].to_numpy(), frame[k + "2"].to_numpy()
        cols.extend([first, last, (last - first) / delta])
    cols.extend((frame.medium == medium).to_numpy(float) for medium in MEDIA)
    return np.column_stack(cols)


def main(history, early, folder):
    train = thermal_windows(pd.read_csv(history))
    receive = pd.read_csv(early)
    receive["temperature"] = 4
    receive["day3"] = 14.0
    receive["donor"] = receive.id
    xb, qb = base_features(train), base_features(receive)
    xi = np.column_stack([xb, transferred_ions(train, train)])
    qi = np.column_stack([qb, transferred_ions(train, receive)])
    tgap = np.asarray(train.day3 - train.day2)
    qgap = np.asarray(receive.day3 - receive.day2)
    y = train.target.to_numpy()
    base = train.mcv2.to_numpy()
    qbase = receive.mcv2.to_numpy()
    bank = {}
    for feature_mode, x, q in (("transfer_ions", xi, qi), ("no_ions", xb, qb)):
        methods = {
            f"ridge_{a}": make_pipeline(StandardScaler(), Ridge(alpha=a))
            for a in (1, 10, 100)
        }
        for leaf in (1, 3, 7):
            for name, est in (
                ("ExtraTrees", ExtraTreesRegressor),
                ("RF", RandomForestRegressor),
            ):
                methods[f"{name}_{leaf}"] = est(
                    n_estimators=96, min_samples_leaf=leaf, n_jobs=1, random_state=5801
                )
        methods["neighbors"] = make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")
        )
        for target in ("direct", "change", "rate"):
            lab = y.copy()
            if target != "direct":
                lab -= base
            if target == "rate":
                lab /= tgap
            for name, model in methods.items():
                pred = model.fit(x, lab).predict(q)
                if target == "rate":
                    pred *= qgap
                if target != "direct":
                    pred += qbase
                bank[f"thermal/{feature_mode}/{name}/{target}"] = pred
        take = np.isfinite(train.na_late) & np.isfinite(train.k_late)
        # Shared CART split learning can select covariates that predict the ions as well as future volume.
        multi = np.column_stack(
            [
                (y - base) / tgap,
                np.asarray(train.na_late) / 5,
                np.asarray(train.k_late) / 5,
            ]
        )
        for name, est in (
            ("ExtraTrees", ExtraTreesRegressor),
            ("RF", RandomForestRegressor),
        ):
            model = est(
                n_estimators=96, min_samples_leaf=3, n_jobs=1, random_state=5801
            )
            pred = model.fit(x[take], multi[take]).predict(q)[:, 0]
            bank[f"thermal/{feature_mode}/{name}/multi_output"] = qbase + qgap * pred
    old_slope = np.asarray((train.mcv2 - train.mcv1) / (train.day2 - train.day1))
    new_slope = np.asarray(
        (receive.mcv2 - receive.mcv1) / (receive.day2 - receive.day1)
    )
    for group, mask in (
        ("all_T", np.ones(len(train), bool)),
        ("4C", train.temperature.to_numpy() == 4),
    ):
        beta = np.clip(
            np.dot(old_slope[mask], ((y - base) / tgap)[mask])
            / np.dot(old_slope[mask], old_slope[mask]),
            0,
            3,
        )
        bank[f"thermal/empirical_capacity/{group}"] = qbase + qgap * beta * new_slope
    vals = np.asarray(list(bank.values()))
    if not np.isfinite(vals).all() or np.any(vals <= 0):
        raise ValueError("Invalid thermal empirical forecast")
    ids = receive.id.to_numpy(str)
    np.savez_compressed(
        folder / "thermal_empirical.npz", ids=ids, names=list(bank), values=vals
    )
    np.savez_compressed(
        folder / "features.npz",
        ids=ids,
        train=xi,
        test=qi,
        train_no_ions=xb,
        test_no_ions=qb,
        y=y,
        train_base=base,
        test_base=qbase,
        train_dt=tgap,
        test_dt=qgap,
    )
    print(
        "Historical windows",
        len(train),
        "same-bag receiving forecasts",
        len(receive),
        "rivals",
        len(bank),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history", type=Path)
    cli.add_argument("early", type=Path)
    cli.add_argument("folder", type=Path)
    main(**vars(cli.parse_args()))
