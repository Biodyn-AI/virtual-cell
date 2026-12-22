"""Issue calibration-only same-track observability forecasts at the physical two-hour decision."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METHODS = [
    "calibration_prevalence",
    "decision_clock_logistic",
    "last_mass_logistic",
    "clock_and_mass_logistic",
    "trajectory_without_clock",
    "trajectory_and_clock",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, brno, dest):
    dest.mkdir(exist_ok=True, parents=True)
    records = {}
    for site, folder in (
        ("York", source / "York"),
        ("Utah", source / "Utah"),
        ("Brno", brno),
    ):
        early = pd.read_csv(
            folder / "early.csv", keep_default_na=False, float_precision="round_trip"
        )
        if early.track_id.duplicated().any():
            raise ValueError(f"Duplicated source track in {site}")
        files = [folder / "early.csv", folder / "calibration.csv"]
        if site == "Brno":
            clock = early.origin_frame.to_numpy(float) * 0.05 + early.time4.to_numpy(
                float
            )
        else:
            files.append(folder / "native_clocks.csv")
            sidecar = pd.read_csv(
                files[-1],
                usecols=["track_id", "final_early_hours"],
                float_precision="round_trip",
            )
            clock = (
                sidecar.set_index("track_id")
                .loc[early.track_id, "final_early_hours"]
                .to_numpy()
            )
        # The calibration table contains IDs only for observations which met the
        # original positive, finite, four-hour, same-object rule.
        target = pd.read_csv(folder / "calibration.csv", usecols=["track_id"]).track_id
        train = early.role.eq("calibration").to_numpy()
        if target.duplicated().any() or not set(target) <= set(early.track_id[train]):
            raise ValueError(f"Non-calibration outcome accessed in {site}")
        y = early.track_id.isin(target).to_numpy(np.int8)
        m = np.log2(early[[f"mass{i}" for i in range(5)]].to_numpy(float))
        times = early[[f"time{i}" for i in range(5)]].to_numpy(float)
        portions = [
            clock[:, None],
            m[:, -1:],
            m - m[:, -1:],
            np.diff(m) / np.diff(times),
            np.diff(times),
        ]
        for col in ("line", "arm", "background"):
            if col in early:
                # The vocabulary comes from calibration only. An unseen context
                # has a zero indicator for every known calibration category.
                levels = sorted(early.loc[train, col].unique())
                portions.append(
                    np.column_stack([early[col].eq(level) for level in levels])
                )
        features = np.column_stack(portions).astype(np.float32)
        if not np.isfinite(features).all() or not train.any() or train.all():
            raise ValueError(f"Unusable enrollment or focal features in {site}")
        np.savez_compressed(
            dest / f"{site}_inputs.npz",
            features=features,
            train=train,
            observed_calibration=y,
        )
        held = early.loc[
            ~train, ["track_id", "site", "acquisition", "well", "line", "arm"]
        ].copy()
        held["decision_hours"] = clock[~train]
        held["last_mass_pg"] = np.exp2(m[~train, -1])
        held.to_csv(
            dest / f"{site}_roster.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        records[site] = {
            "calibration": int(train.sum()),
            "calibration_observed": len(target),
            "held": len(held),
            "physical_sources": {p.name: digest(p) for p in files},
            "clock_breaks": np.quantile(clock[train], [0.25, 0.5, 0.75]).tolist(),
            "mass_breaks": np.quantile(
                np.exp2(m[train, -1]), [0.25, 0.5, 0.75]
            ).tolist(),
        }
    (dest / "input_receipt.json").write_text(json.dumps(records, indent=2) + "\n")


def predict(x, train, observed_calibration):
    y = observed_calibration[train]
    prevalence = (y.sum() + 0.5) / (len(y) + 1)
    predictions = np.full((int((~train).sum()), len(METHODS)), prevalence)
    if np.unique(y).size < 2:
        return predictions
    for i, cols in enumerate(([0], [1], [0, 1], slice(1, None), slice(None)), 1):
        xt = x[:, cols]
        if i < 4:
            model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=300, C=1.0)
            )
        else:
            model = HistGradientBoostingClassifier(
                max_iter=80,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                learning_rate=0.07,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=230625,
            )
        model.fit(xt[train], y)
        predictions[:, i] = np.clip(
            model.predict_proba(xt[~train])[:, 1], 1e-6, 1 - 1e-6
        )
    return predictions


def scored(available, prob):
    y = np.asarray(available, dtype=int)
    varied = len(np.unique(y)) > 1
    return {
        "issued": len(y),
        "observed": int(y.sum()),
        "observed_fraction": float(y.mean()),
        "predicted_fraction": float(np.mean(prob)),
        "brier": float(np.mean((prob - y) ** 2)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, prob)) if varied else None,
        "average_precision": float(average_precision_score(y, prob))
        if varied
        else None,
    }


def seal(root):
    paths = [root / "input_receipt.json", root / "plan.md", root / "issuing_code.py"]
    for site in ("York", "Utah", "Brno"):
        src = root / f"{site}_inputs.npz"
        path = root / f"{site}_forecast.npz"
        with (
            np.load(src, allow_pickle=False) as inputs,
            np.load(path, allow_pickle=False) as preds,
        ):
            p = preds["probabilities"]
            if (
                p.shape != ((~inputs["train"]).sum(), len(METHODS))
                or not np.isfinite(p).all()
                or np.any((p <= 0) | (p >= 1))
            ):
                raise ValueError(f"Incomplete probability forecasts {site}")
        paths.extend([src, path, root / f"{site}_roster.csv.gz"])
    receipt = {
        "model": METHODS[-1],
        "methods": METHODS,
        "files": {path.name: digest(path) for path in paths},
    }
    target = root / "observability_seal.json"
    serial = json.dumps(receipt, indent=2) + "\n"
    if target.exists() and target.read_text() != serial:
        raise ValueError("An existing observability seal differs")
    target.write_text(serial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("brno_tables", type=Path)
    prep.add_argument("directory", type=Path)
    fit = sub.add_parser("fit")
    fit.add_argument("input", type=Path)
    fit.add_argument("output", type=Path)
    finalize = sub.add_parser("seal")
    finalize.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.brno_tables, args.directory)
    elif args.action == "fit":
        with np.load(args.input, allow_pickle=False) as inputs:
            probabilities = predict(
                inputs["features"], inputs["train"], inputs["observed_calibration"]
            )
        np.savez_compressed(args.output, probabilities=probabilities)
    else:
        seal(args.directory)
