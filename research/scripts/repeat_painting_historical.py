"""Transfer the nuclear-to-cell shape relationship between measured human U2OS assays."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.linear_model import Ridge


def marginal(reference, values):
    """Use mid-ranks at ties and bounded normal scores at unobserved extremes."""
    output = np.empty_like(values, dtype=float)
    for j, col in enumerate(reference.T):
        ordered = np.sort(col)
        left = np.searchsorted(ordered, values[:, j], "left")
        right = np.searchsorted(ordered, values[:, j], "right")
        output[:, j] = ndtri((0.5 * (left + right) + 0.5) / (len(col) + 1))
    return output


def historical_copula(x, y, sites, local, body, query, nonlinear=None):
    transformed_x = []
    transformed_y = []
    weight = []
    for site in np.unique(sites):
        select = sites == site
        transformed_x.append(marginal(x[select], x[select]))
        transformed_y.append(marginal(y[select], y[select]))
        weight.extend(np.full(int(select.sum()), 1 / select.sum()))
    model = Ridge(alpha=0.025 * len(transformed_x)) if nonlinear is None else nonlinear
    if nonlinear is not None:
        weight = np.asarray(weight) / np.mean(weight)
    model.fit(
        np.vstack(transformed_x),
        np.vstack(transformed_y),
        sample_weight=np.array(weight),
    )
    z = model.predict(marginal(local, query))
    if z.ndim == 1:
        z = z[:, None]
    return np.column_stack(
        [np.quantile(body[:, j], ndtr(z[:, j])) for j in range(body.shape[1])]
    )


def physical_mean(values):
    complete = np.isfinite(values).all(axis=2)
    total = np.where(complete[:, :, None], values, 0.0).sum(axis=0)
    return np.divide(
        total,
        complete.sum(0)[:, None],
        out=np.full_like(total, np.nan),
        where=complete.any(0)[:, None],
    )


def history(root):
    # Disjoint historical assays are read before using any new receiving output.
    stored = {}
    for suite in (
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
        "confirmation_d",
    ):
        with (
            np.load(root / suite / "inputs.npz") as inputs,
            np.load(root / suite / "truth.npz") as truth,
        ):
            ids = inputs["ids"]
            if not np.array_equal(ids, truth["ids"]):
                raise ValueError("Historical compound ordering mismatch")
            for key in inputs.files:
                if not key.startswith("profile"):
                    continue
                site = int(key.removeprefix("profile"))
                if site in (7, 15):
                    raise ValueError("Receiving center appeared in history")
                profile = physical_mean(inputs[key])
                if key in truth:
                    measured = physical_mean(truth[key])
                    profile = np.where(inputs["anchor"][:, None], profile, measured)
                available = np.where(np.isfinite(profile).all(1))[0]
                lab = stored.setdefault(site, {})
                for i in available:
                    lab.setdefault(str(ids[i]), profile[i])
    site_ids = []
    ids = []
    profiles = []
    for site, lab in sorted(stored.items()):
        selected = sorted(
            lab,
            key=lambda k: hashlib.sha256(f"shape-history/{site}/{k}".encode()).digest(),
        )[:4096]
        site_ids.extend([site] * len(selected))
        ids.extend(selected)
        profiles.extend(lab[k] for k in selected)
    p = np.asarray(profiles)
    np.savez_compressed(
        root / "historical_transfer/history.npz",
        x=p[:, 8:16],
        y=p[:, :8],
        site=np.array(site_ids),
        id=np.array(ids),
    )
    print(
        "Approved historical site counts",
        dict(zip(*np.unique(site_ids, return_counts=True))),
        flush=True,
    )


def verify_history(root):
    import csv
    import gzip
    import json

    folder = root / "historical_transfer"
    with gzip.open(root / "euopenscreen/jump_chemical_parents.csv.gz", "rt") as stream:
        parents = {
            row["id"]: row["parent"].split("-")[0]
            for row in csv.DictReader(stream)
            if row["parent"]
        }
    with gzip.open(folder / "chemistry.csv.gz", "rt") as stream:
        incoming = {row["connectivity"] for row in csv.DictReader(stream)}
    with np.load(folder / "history.npz") as archive:
        ids = archive["id"]
        allowed = np.array([i in parents for i in ids])
        if any(parents[i] in incoming for i in ids[allowed]):
            raise ValueError("A historical and a new receiving chemical share a parent")
        np.savez_compressed(
            folder / "history_verified.npz",
            **{k: archive[k][allowed] for k in archive.files},
        )
        report = {
            "original": len(ids),
            "verified": int(allowed.sum()),
            "excluded_ids": sorted(set(ids[~allowed])),
            "overlap": 0,
        }
    (folder / "history_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report, flush=True)


def fit_site(history_file, inputs, site, weights, device, method, body_features):
    import sys
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    original = (
        "Area",
        "Compactness",
        "Eccentricity",
        "Extent",
        "FormFactor",
        "MajorAxisLength",
        "MinorAxisLength",
        "Solidity",
    )
    local_names = inputs["features"].tolist()
    local_columns = [
        local_names.index("Cells_AreaShape_" + original[j]) for j in body_features
    ]
    body_raw = inputs[f"profile{site}"][:, :, local_columns]
    nuclei = physical_mean(inputs[f"nuclei{site}"])
    xy = physical_mean(inputs[f"coords{site}"])
    body = physical_mean(body_raw)
    anchor = inputs["anchor"]
    if np.isfinite(body_raw[:, ~anchor]).any():
        raise ValueError("Held cell bodies appeared")
    usable = np.isfinite(nuclei).all(1)
    fit = anchor & usable & np.isfinite(body).all(1)
    held = (~anchor) & usable
    assigned = np.isfinite(inputs[f"nuclei{site}"]).all(2)
    # The number of available plates varies by compound. Missing plate location does not
    # disqualify an otherwise complete assay, and its absence is an input feature.
    observable = np.c_[
        nuclei, np.nan_to_num(xy), np.isfinite(xy).all(1), assigned.T.astype(float)
    ]
    prior = historical_copula(
        history_file["x"],
        history_file["y"][:, body_features],
        history_file["site"],
        nuclei[fit],
        body[fit],
        nuclei[usable],
    )
    estimated = np.full_like(body, np.nan)
    estimated[usable] = prior
    expanded = np.c_[observable, estimated]
    baseline = estimated[held]
    truth = body[fit]
    if method == "catboost":
        from catboost import CatBoostRegressor

        params = dict(
            iterations=210,
            depth=5,
            learning_rate=0.055,
            thread_count=2,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
        bank = {}
        for key, features, with_offset in (
            ("local", observable, False),
            ("history_residual", expanded, True),
        ):
            offset = estimated if with_offset else np.zeros_like(estimated)
            columns = []
            for j in range(truth.shape[1]):
                response = truth[:, j] - offset[fit, j]
                if np.ptp(response) == 0:
                    value = np.full(held.sum(), response[0])
                else:
                    model = CatBoostRegressor(loss_function="MAE", **params)
                    model.fit(features[fit], response)
                    value = model.predict(features[held])
                columns.append(value + offset[held, j])
            bank[key] = np.column_stack(columns)
        bank["rank_history"] = historical_copula(
            history_file["x"],
            history_file["y"][:, body_features],
            history_file["site"],
            nuclei[fit],
            truth,
            nuclei[held],
            CatBoostRegressor(loss_function="MultiRMSE", **params),
        )
        bank["history_mix"] = (bank["history_residual"] + bank["rank_history"]) / 2
    elif method == "spatial":
        from repeat_painting_spatial import local_outputs

        chemistry = inputs["ids"][fit]
        order = sorted(
            range(len(chemistry)),
            key=lambda i: hashlib.sha256(chemistry[i].encode()).digest(),
        )
        folds = np.empty(len(order), dtype=int)
        folds[order] = np.arange(len(order)) % (5 if len(order) >= 30 else 3)
        cv = np.empty_like(truth)
        for fold in np.unique(folds):
            valid = folds == fold
            cv[valid] = historical_copula(
                history_file["x"],
                history_file["y"][:, body_features],
                history_file["site"],
                nuclei[fit][~valid],
                truth[~valid],
                nuclei[fit][valid],
            )
        plates = inputs[f"plates{site}"][assigned.argmax(0)]
        location = np.nan_to_num(xy)
        bank = local_outputs(
            cv,
            baseline,
            truth,
            location[fit],
            plates[fit],
            location[held],
            plates[held],
            folds,
        )
    elif method == "statistical":
        bank = {
            "copula_only": baseline,
            "calibration_median": np.broadcast_to(
                np.median(truth, axis=0), baseline.shape
            ),
        }
        for label, model in {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=15)),
            "huber": make_pipeline(
                StandardScaler(), MultiOutputRegressor(HuberRegressor(max_iter=1000))
            ),
            "forest": ExtraTreesRegressor(
                n_estimators=180,
                min_samples_leaf=3,
                max_features=0.8,
                random_state=42,
                n_jobs=1,
            ),
        }.items():
            for kind, features, offset in (
                ("local", observable, 0 * estimated),
                ("history_direct", expanded, 0 * estimated),
                ("history_residual", expanded, estimated),
            ):
                model.fit(features[fit], truth - offset[fit])
                bank[label + "_" + kind] = model.predict(features[held]) + offset[held]
        bank["local_history_mix"] = (
            bank["huber_local"]
            + bank["forest_history_residual"]
            + bank["ridge_history_direct"]
        ) / 3
    else:
        from repeat_tabicl_regression import tabicl_predict

        bank = {}
        for kind, features, has_prior in (
            ("local", observable, False),
            ("history_direct", expanded, False),
            ("history_residual", expanded, True),
        ):
            offset = estimated if has_prior else np.zeros_like(estimated)
            means = []
            medians = []
            for j in range(truth.shape[1]):
                values = truth[:, j] - offset[fit, j]
                if np.ptp(values) == 0:
                    pred = {
                        k: np.full(held.sum(), values[0]) for k in ("mean", "median")
                    }
                else:
                    pred = tabicl_predict(
                        features[fit],
                        values,
                        features[held],
                        weights,
                        device,
                        8,
                        query_batch_size=192,
                    )
                means.append(pred["mean"] + offset[held, j])
                medians.append(pred["median"] + offset[held, j])
            bank[kind + "_mean"] = np.stack(means, axis=1)
            bank[kind + "_median"] = np.stack(medians, axis=1)
            print(
                site, kind, int(fit.sum()), int(held.sum()), file=sys.stderr, flush=True
            )
        bank["direct_residual_mix"] = (
            bank["history_direct_median"] + bank["history_residual_median"]
        ) / 2
    names = sorted(bank)
    values = np.stack([bank[k] for k in names], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite issued predictions")
    return {
        f"ids{site}": inputs["ids"][held],
        f"anchors{site}": inputs["ids"][fit],
        f"labels{site}": np.array(names),
        f"values{site}": values,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "method",
        choices=[
            "assemble",
            "verify",
            "statistical",
            "spatial",
            "foundation",
            "catboost",
        ],
    )
    p.add_argument("root", type=Path)
    p.add_argument("--site", type=int)
    p.add_argument("--weights", type=Path)
    p.add_argument("--folder", default="historical_transfer")
    p.add_argument("--verified", action="store_true")
    p.add_argument("--body", nargs="+", type=int, default=list(range(8)))
    args = p.parse_args()
    if args.method == "assemble":
        history(args.root)
    elif args.method == "verify":
        verify_history(args.root)
    else:
        out = args.root / args.folder
        with (
            np.load(
                args.root
                / "historical_transfer"
                / ("history_verified.npz" if args.verified else "history.npz")
            ) as h,
            np.load(out / "inputs.npz") as z,
        ):
            pred = fit_site(
                h, z, args.site, args.weights, "cpu", args.method, args.body
            )
        destination = out / "verified" if args.verified else out
        destination.mkdir(exist_ok=True)
        np.savez_compressed(destination / f"{args.method}_{args.site}.npz", **pred)
