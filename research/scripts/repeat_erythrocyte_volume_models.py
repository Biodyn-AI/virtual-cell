"""Issue donor MCV forecasts using historical trajectories and two observable blood counts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIELDS = ("hct", "hgb", "mch", "mchc", "mcv", "rbc")
SOLID_VOLUME = 0.735
MEDIA = ("SAGM", "PAGGS-M", "MAP", "CPDA")
SITES = ("Iceland", "Cuttack", "Beijing", "Krakow", "Berlin", "Kumasi")


def windows(observations):
    records = []
    for _, donor in observations.groupby("id", sort=False):
        for first, second, third in itertools.combinations(
            donor.sort_values("day").itertuples(), 3
        ):
            previous, future = second.day - first.day, third.day - second.day
            if not (
                4 <= previous <= 10.1
                and 4 <= future <= 10.1
                and abs(previous - future) <= 2.1
            ):
                continue
            row = {
                "id": first.id,
                "site": first.site,
                "medium": first.medium,
                "cohort": "documented",
                "day1": first.day,
                "day2": second.day,
                "day3": third.day,
                "target": third.mcv,
            }
            for k in FIELDS:
                row[k + "1"], row[k + "2"] = getattr(first, k), getattr(second, k)
            records.append(row)
    return pd.DataFrame(records)


def peer_values(frame, signal):
    """Use other eligible donors with the same storage medium and exact earlier draws."""
    signal = np.asarray(signal, float)
    grouped = frame.reset_index(drop=True).groupby(
        ["site", "medium", "day1", "day2"], sort=False
    )
    answer = np.empty(len(frame))
    documented = frame["cohort"].to_numpy() == "documented"
    ids = frame["id"].to_numpy()
    for pos in grouped.indices.values():
        for i in pos:
            peers = pos[documented[pos] & (ids[pos] != ids[i])]
            answer[i] = np.median(signal[peers]) if len(peers) else signal[i]
    return answer


def physical_prediction(frame, solid, individual, damping):
    # The donor's hemoglobin-associated volume stays at its last measured value.
    # A dimensionless water-expansion rate transports across different initial cell sizes.
    water1 = np.asarray(frame.mcv1 - solid * SOLID_VOLUME * frame.mch1)
    water2 = np.asarray(frame.mcv2 - solid * SOLID_VOLUME * frame.mch2)
    if np.any(np.minimum(water1, water2) <= 0):
        raise ValueError("Nonpositive water-available volume")
    rate = (water2 / water1 - 1) / np.asarray(frame.day2 - frame.day1)
    conditional = individual * rate + (1 - individual) * peer_values(frame, rate)
    return np.asarray(frame.mcv2) + damping * water2 * conditional * np.asarray(
        frame.day3 - frame.day2
    )


def features(frame):
    previous = np.asarray(frame.day2 - frame.day1)
    out = [np.asarray(frame.day1), previous, np.asarray(frame.day3 - frame.day2)]
    for k in FIELDS:
        first, second = frame[k + "1"].to_numpy(), frame[k + "2"].to_numpy()
        rate = (second - first) / previous
        out.extend([first, second, rate, peer_values(frame, rate)])
    for k in (1, 2):
        out.extend(
            [
                np.asarray(1000 * frame[f"hct{k}"] / frame[f"rbc{k}"]),
                np.asarray(100 * frame[f"mch{k}"] / frame[f"mchc{k}"]),
                np.asarray(frame[f"mcv{k}"] - SOLID_VOLUME * frame[f"mch{k}"]),
            ]
        )
    out.extend((frame.medium == level).to_numpy(float) for level in MEDIA)
    out.extend((frame.site == level).to_numpy(float) for level in SITES)
    matrix = np.column_stack(out)
    if not np.isfinite(matrix).all():
        raise ValueError("Missing or undefined early feature")
    return matrix


def residual_model(train, receive, leaf=3):
    forest = ExtraTreesRegressor(
        n_estimators=128,
        min_samples_leaf=leaf,
        random_state=5701,
        n_jobs=1,
        max_features=1.0,
    )
    forest.fit(features(train), np.asarray(train.target - train.mcv2))
    return np.asarray(receive.mcv2) + forest.predict(features(receive))


def candidates(train, receive):
    emp = residual_model(train, receive)
    predictions = {}
    for solid, individual, damp in itertools.product(
        (0.0, 0.5, 1.0), (0.0, 0.5, 1.0), (0.25, 0.5, 1.0)
    ):
        mech = physical_prediction(receive, solid, individual, damp)
        for blend in (0.0, 0.5):
            name = (
                f"water/solid_{solid:g}/own_{individual:g}/flux_{damp:g}/tree_{blend:g}"
            )
            predictions[name] = (1 - blend) * mech + blend * emp
    return predictions


def simple(train, receive):
    before, last = receive.mcv1.to_numpy(), receive.mcv2.to_numpy()
    dt = np.asarray(receive.day2 - receive.day1)
    horizon = np.asarray(receive.day3 - receive.day2)
    age_ratio = horizon / dt
    speed = (last - before) / dt
    peer = peer_values(receive, speed)
    old_rate = np.median(
        np.asarray(train.target - train.mcv2) / np.asarray(train.day3 - train.day2)
    )
    bank = {"constant": last, "population_drift": last + horizon * old_rate}
    for frac, own in itertools.product(
        (0.0, 0.25, 0.5, 0.75, 1, 1.5), (0, 0.25, 0.5, 0.75, 1)
    ):
        bank[f"raw/damping_{frac:g}/own_{own:g}"] = last + frac * horizon * (
            own * speed + (1 - own) * peer
        )
    for k, formula in (
        ("cell_fraction", lambda t: 1000 * receive[f"hct{t}"] / receive[f"rbc{t}"]),
        ("hemoglobin", lambda t: 100 * receive[f"mch{t}"] / receive[f"mchc{t}"]),
    ):
        x1, x2 = np.asarray(formula(1)), np.asarray(formula(2))
        for damp in (0, 0.25, 0.5, 1):
            bank[f"ratio/{k}/damping_{damp:g}"] = x2 + damp * (x2 - x1) * age_ratio
            bank[f"ratio_reanchored/{k}/damping_{damp:g}"] = (
                last + damp * (x2 - x1) * age_ratio
            )
    # Carry per-cell Hb through an extrapolated concentration, with the same peer access.
    for own in (0, 0.5, 1):
        cspeed = np.asarray(receive.mchc2 - receive.mchc1) / dt
        cn = np.asarray(receive.mchc2) + horizon * (
            own * cspeed + (1 - own) * peer_values(receive, cspeed)
        )
        bank[f"hemoglobin_concentration/own_{own:g}"] = (
            100 * np.asarray(receive.mch2) / np.maximum(cn, 1)
        )
    for scale in (0.25, 0.5, 1, 2, 4):
        # A deployable shrinkage approximation treating variation in two measured levels as noise.
        noise = np.median(np.abs(speed - peer)) * scale
        weight = np.abs(speed - peer) / (np.abs(speed - peer) + noise + 1e-12)
        bank[f"empirical_bayes/noise_{scale:g}"] = last + horizon * (
            peer + weight * (speed - peer)
        )
    return bank


def learned(train, receive):
    x, q = features(train), features(receive)
    methods = {
        f"ridge_{a}": make_pipeline(StandardScaler(), Ridge(alpha=a))
        for a in (0.1, 1, 10, 100)
    }
    methods["huber"] = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    for k in (3, 7):
        methods[f"knn_{k}"] = make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=min(len(train), k), weights="distance"),
        )
    for leaf in (1, 3, 7):
        for prefix, cls in (
            ("extra_trees", ExtraTreesRegressor),
            ("rf", RandomForestRegressor),
        ):
            methods[f"{prefix}_{leaf}"] = cls(
                n_estimators=128, min_samples_leaf=leaf, random_state=5701, n_jobs=1
            )
    bank = {}
    for target in ("direct", "change", "rate"):
        for name, est in methods.items():
            label = np.asarray(train.target)
            if target != "direct":
                label = label - np.asarray(train.mcv2)
            if target == "rate":
                label = label / np.asarray(train.day3 - train.day2)
            estimate = est.fit(x, label).predict(q)
            if target == "rate":
                estimate = estimate * np.asarray(receive.day3 - receive.day2)
            if target != "direct":
                estimate = estimate + np.asarray(receive.mcv2)
            bank[f"{name}/{target}"] = estimate
    return bank


def main(source, model):
    historical = windows(pd.read_csv(model / "development/hemograms.csv"))
    main_train = historical.loc[historical.site != "Kumasi"].reset_index(drop=True)
    scores = {}
    for site in main_train.site.unique():
        train = main_train.loc[main_train.site != site].reset_index(drop=True)
        test = main_train.loc[main_train.site == site].reset_index(drop=True)
        for name, pred in candidates(train, test).items():
            err = (
                pd.Series(abs(np.asarray(test.target) - pred))
                .groupby(test.id)
                .mean()
                .mean()
            )
            scores.setdefault(name, {})[site] = float(err)
    objective = lambda k: float(np.mean(list(scores[k].values())))
    nominee = min(scores, key=objective)
    no_solid = min((k for k in scores if k.startswith("water/solid_0/")), key=objective)
    test = pd.read_csv(source / "early.csv")
    test["day3"] = 14.0
    bank = {
        **candidates(main_train, test),
        **simple(main_train, test),
        **learned(main_train, test),
    }
    bank["published_nominee"] = bank[nominee].copy()
    bank["selected_no_solid"] = bank[no_solid].copy()
    bank["same_parameters_no_solid"] = bank[
        nominee.replace(nominee.split("/")[1], "solid_0")
    ].copy()
    values = np.asarray(list(bank.values()))
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Incomplete volume forecast")
    np.savez_compressed(
        model / "parts/classical.npz",
        ids=test.id.to_numpy(str),
        names=list(bank),
        values=values,
    )
    np.savez_compressed(
        model / "public/features.npz",
        train=features(main_train),
        test=features(test),
        y=main_train.target.to_numpy(),
        train_base=main_train.mcv2.to_numpy(),
        test_base=test.mcv2.to_numpy(),
        train_dt=(main_train.day3 - main_train.day2).to_numpy(),
        test_dt=(test.day3 - test.day2).to_numpy(),
        ids=test.id.to_numpy(str),
    )
    # Preserve the held-center scores and exactly which physiological contribution was selected.
    summary = {
        "nominee": nominee,
        "zero_solid_nominee": no_solid,
        "held_center_errors": scores,
        "historical_windows": main_train.groupby("site").size().to_dict(),
        "historical_center_weight": "equal, mean within donor or reported group",
        "mean_difference_from_component": float(
            np.abs(bank["published_nominee"] - bank["extra_trees_3/change"]).mean()
        ),
        "mean_difference_without_solid": float(
            np.abs(bank["published_nominee"] - bank["same_parameters_no_solid"]).mean()
        ),
        "tested_historical_only": {},
    }
    extra = historical.loc[historical.site == "Kumasi"].reset_index(drop=True)
    preds = candidates(main_train, extra)
    summary["tested_historical_only"]["Kumasi"] = {
        "candidate_error": float(abs(preds[nominee] - extra.target).mean()),
        "constant_error": float(abs(extra.mcv2 - extra.target).mean()),
    }
    (model / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(nominee, len(bank), summary["mean_difference_without_solid"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    main(**vars(cli.parse_args()))
