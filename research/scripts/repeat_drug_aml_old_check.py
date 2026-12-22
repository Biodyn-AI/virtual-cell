"""Check a frozen empirical copula correction on 30 additional older calibration drugs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_drug_aml_copula import forecast_distribution
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_boosting import fit_one
from repeat_drug_tabicl_data import encode
from repeat_tabicl_regression import tabicl_predict


def ordered(value, prefix):
    return hashlib.sha256((prefix + "/" + value).encode()).digest()


def run(folder, followup, weights):
    destination = followup / "development"
    if not (destination / "frozen_chemical_check.md").is_file():
        raise ValueError("Missing frozen development protocol")
    overlap = set(
        json.loads((followup / "chemistry_verified.json").read_text())[
            "also_in_prior_primary_cohort"
        ]
    )
    with np.load(folder / "native.npz") as archive:
        calibration = archive["training"]
        eligible = set(archive["drug"][calibration]) - overlap
        keys = sorted(
            eligible, key=lambda k: ordered(k, "aml-copula-chemical-check-v1")
        )[:30]
        keep = calibration & np.isin(archive["drug"], keys)
        native = {
            k: archive[k][keep]
            for k in (
                "drug",
                "family",
                "site",
                "target_train",
                "neighbors",
                "concentrations_log10",
            )
        }
    drug, family, site, actual, observed = (
        native[k] for k in ("drug", "family", "site", "target_train", "neighbors")
    )
    if len(keys) != 30 or not np.isfinite(actual).all() or overlap.intersection(keys):
        raise ValueError(
            "Wrong development chemistry or unavailable older calibration labels"
        )
    allocation = {}
    for lab in np.unique(site):
        donors = sorted(
            set(family[site == lab]), key=lambda k: ordered(k, "old-aml-context-v1")
        )
        allocation.update({d: j % 3 for j, d in enumerate(donors)})
    fold = np.array([allocation[d] for d in family])
    accumulated = {}
    for part in range(3):
        train = fold == part
        test = ~train
        native["training"] = train
        native["target_train"] = np.where(train, actual, np.nan)
        archive = destination / f"chemical_check_fold{part}.npz"
        if archive.exists():
            with np.load(archive) as bank:
                if not np.array_equal(bank["row"], np.flatnonzero(test)):
                    raise ValueError("Saved development queries differ")
                predictions = dict(
                    zip(bank["names"].tolist(), bank["values"], strict=True)
                )
        else:
            packet = encode(native)
            public = tabicl_predict(
                packet["train_X"],
                packet["train_y"],
                packet["test_X"],
                str(weights),
                "cpu",
                8,
            )
            direct = public["median"]
            pred = {
                "direct_median": direct,
                "direct_mean": public["mean"],
                "log_linear": packet["test_linear"],
            }
            pred["median_with_15pct_mean"] = 0.85 * direct + 0.15 * public["mean"]
            valid = np.array(
                [
                    int.from_bytes(ordered(d, "drug-boost-v1")[:8], "big") % 5 == 0
                    for d in family[train]
                ]
            )
            tree = []
            for engine in ("xgboost", "lightgbm", "catboost"):
                for prior in ("linear", "hill"):
                    extra, _ = fit_one(
                        engine,
                        "mae",
                        packet["train_X"],
                        packet["train_y"] - packet["train_" + prior],
                        family[train],
                        valid,
                        packet["test_X"],
                    )
                    tree.append(extra + packet["test_" + prior])
            pred["three_engine_residual_mean"] = np.mean(tree, axis=0)
            for name in (
                "one_component",
                "three_components",
                "drug_median",
                "lab_median",
            ):
                pred[name] = np.empty(len(direct))
            for lab in np.unique(site):
                fit = train & (site == lab)
                query = test & (site == lab)
                rows = site[test] == lab
                for count, name in [(1, "one_component"), (3, "three_components")]:
                    pred[name][rows] = forecast_distribution(
                        np.c_[observed[fit], actual[fit]],
                        drug[fit],
                        observed[query],
                        drug[query],
                        count,
                    )
                prior = np.median(actual[fit])
                pred["lab_median"][rows] = prior
                centers = {
                    k: np.median(actual[fit & (drug == k)])
                    for k in np.unique(drug[fit])
                }
                pred["drug_median"][rows] = [centers.get(k, prior) for k in drug[query]]
            for name in (
                "one_component",
                "three_components",
                "drug_median",
                "lab_median",
            ):
                pred["15pct_" + name] = 0.85 * direct + 0.15 * pred[name]
            predictions = pred
            np.savez_compressed(
                archive,
                row=np.flatnonzero(test),
                names=list(pred),
                values=list(pred.values()),
            )
            print("older calibration chemical fold", part + 1, flush=True)
        for name, value in predictions.items():
            accumulated.setdefault(name, np.zeros(len(actual)))[test] += (
                np.abs(value - actual[test]) / 2
            )
    report = {}
    for lab in np.unique(site):
        use = site == lab
        groups = family[use]
        rows = sorted(set(groups))
        mae = {
            name: float(np.mean([error[use][groups == d].mean() for d in rows]))
            for name, error in accumulated.items()
        }
        report[lab] = {
            "patients": len(rows),
            "compounds": len(set(drug[use])),
            "curves": int(use.sum()),
            "mae": mae,
            "gain_vs_direct_median": {
                k: mae["direct_median"] - v for k, v in mae.items()
            },
        }
    write_json(
        destination / "aml_older_chemical_check.json",
        {
            "protocol_sha256": digest(destination / "frozen_chemical_check.md"),
            "nominated": "15pct_three_components",
            "chemical_keys": keys,
            "sites": report,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "followup", "weights"):
        parser.add_argument(key, type=Path)
    opt = parser.parse_args()
    run(opt.folder, opt.followup, opt.weights)
