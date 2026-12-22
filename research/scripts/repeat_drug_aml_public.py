"""Prepare older donor-disjoint predictions and run external public assay competitors."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from repeat_drug_aml_copula import forecast_distribution
from repeat_drug_aml_old_check import ordered
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_data import encode
from repeat_kumo_regression import CHECKPOINTS, kumo_predict
from repeat_tabicl_regression import tabicl_predict


def source_packet(folder, historical, panel):
    out = folder / "development"
    keys = (
        json.loads((folder / "chemistry_verified.json").read_text())[
            "also_in_prior_primary_cohort"
        ]
        if panel == "shared"
        else json.loads((out / "aml_older_chemical_check.json").read_text())[
            "chemical_keys"
        ]
    )
    with np.load(historical / "native.npz") as z:
        keep = z["training"] & np.isin(z["drug"], keys)
        native = {
            k: z[k][keep]
            for k in (
                "drug",
                "family",
                "site",
                "target_train",
                "neighbors",
                "concentrations_log10",
            )
        }
    drug, family, site, y = [
        native[k] for k in ("drug", "family", "site", "target_train")
    ]
    train = np.zeros(len(y), bool)
    query = np.zeros(len(y), bool)
    for lab in np.unique(site):
        donors = sorted(
            set(family[site == lab]), key=lambda k: ordered(k, "old-aml-context-v1")
        )
        for j, person in enumerate(donors):
            rows = np.flatnonzero(family == person)
            if j % 3 == 0:
                train[rows] = True
            else:
                selected = sorted(
                    rows,
                    key=lambda i: ordered(
                        drug[i] + "/" + person, "public-aml-prior-pilot-v1"
                    ),
                )[:4]
                query[selected] = True
    visible = train | query
    table = {k: v[visible] for k, v in native.items()}
    table["training"] = train[visible]
    table["target_train"] = np.where(train[visible], y[visible], np.nan)
    np.savez_compressed(out / f"source_{panel}_native.npz", **table)
    np.savez_compressed(out / f"source_{panel}_inputs.npz", **encode(table))
    np.savez_compressed(
        out / f"source_{panel}_target.npz",
        actual=y[query],
        site=site[query],
        family=family[query],
        drug=drug[query],
    )


def public_predictions(inputs, output, engine, weights):
    with np.load(inputs) as z:
        x, y, q = z["train_X"], z["train_y"], z["test_X"]
    if engine.startswith("kumo_"):
        value = kumo_predict(
            x, y, q, weights, size=engine.split("_")[1], n_estimators=8
        )
    elif engine == "tabicl":
        value = tabicl_predict(x, y, q, str(weights), "cpu", 8)
    else:
        import torch
        from tabdpt import TabDPTRegressor, distribution_mean, distribution_median

        torch.set_num_threads(1)
        model = TabDPTRegressor(
            model_weight_path=str(weights),
            device="cpu",
            use_flash=False,
            compile=False,
            verbose=False,
        )
        model.fit(x, y)
        # The pinned default draws a seeded subsample from all calibration rows for each ensemble member.
        prediction = model.predict(
            q,
            n_ensembles=8,
            context_size=min(1536, len(x)),
            batch_size=128,
            seed=42,
            output_type="full",
        )
        value = {
            "mean": distribution_mean(prediction),
            "median": distribution_median(prediction),
        }
    if not all(
        np.asarray(v).shape == (len(q),) and np.isfinite(v).all()
        for v in value.values()
    ):
        raise ValueError("Public predictor returned incomplete queries")
    np.savez_compressed(output, **value)


def store_public(inputs, output, engine, weights):
    checksum = (
        CHECKPOINTS[engine.split("_")[1]]
        if engine.startswith("kumo_")
        else digest(weights)
    )
    expected = {"inputs": digest(inputs), "engine": engine, "weights": checksum}
    receipt = output.with_suffix(".receipt.json")
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            if any(saved[k] != v for k, v in expected.items()) or saved[
                "output"
            ] != digest(output):
                raise ValueError(
                    "Saved public-model receipt differs from requested fit"
                )
            return
        staged = output.with_suffix(".pending.npz")
        public_predictions(inputs, staged, engine, weights)
        staged.replace(output)
        write_json(receipt, {**expected, "output": digest(output)})


def patient_copula(native, components):
    train = native["training"]
    test = ~train
    y = native["target_train"]
    obs = native["neighbors"]
    drug = native["drug"]
    site = native["site"]
    out = np.empty(test.sum())
    for lab in np.unique(site[test]):
        tr = train & (site == lab)
        q = test & (site == lab)
        out[site[test] == lab] = forecast_distribution(
            np.c_[obs[tr], y[tr]], drug[tr], obs[q], drug[q], components
        )
    return out


def basis(folder, panel):
    out = folder / "development"
    medians = []
    for engine in ("tabicl", "kumo_large", "tabdpt"):
        with np.load(out / f"source_{panel}_{engine}.npz") as z:
            medians.append(z["median"])
    with np.load(out / f"source_{panel}_native.npz") as z:
        medians.append(patient_copula(z, 3))
    with np.load(out / f"source_{panel}_target.npz") as target:
        if not all(v.shape == target["actual"].shape for v in medians):
            raise ValueError("Source prediction rows differ")
        np.savez_compressed(
            out / f"public_{panel}_basis.npz", basis=np.stack(medians), **dict(target)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("source")
    prep.add_argument("folder", type=Path)
    prep.add_argument("historical", type=Path)
    prep.add_argument("panel", choices=["shared", "check"])
    fit = commands.add_parser("fit")
    fit.add_argument("inputs", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument(
        "engine",
        choices=["kumo_small", "kumo_medium", "kumo_large", "tabdpt", "tabicl"],
    )
    fit.add_argument("weights", type=Path)
    join = commands.add_parser("basis")
    join.add_argument("folder", type=Path)
    join.add_argument("panel", choices=["shared", "check"])
    o = p.parse_args()
    if o.command == "source":
        source_packet(o.folder, o.historical, o.panel)
    elif o.command == "basis":
        basis(o.folder, o.panel)
    else:
        store_public(o.inputs, o.output, o.engine, o.weights)
