"""Decompose held tracking errors without refitting a predictor or modifying its registrations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def physical_weights(frame):
    """Give each date, then each drug, then each original well an equal contribution."""
    dates = frame.date.nunique()
    drugs = frame.groupby("date").drug.transform("nunique")
    wells = frame.groupby(["date", "drug"]).well.transform("nunique")
    cells = frame.groupby(["date", "drug", "well"]).well.transform("size")
    return (1 / (dates * drugs * wells * cells)).to_numpy()


def components(pred, truth, weight):
    p_bar = weight @ pred
    y_bar = weight @ truth
    p_centered = pred - p_bar
    y_centered = truth - y_bar
    cov = weight @ (p_centered * y_centered)
    row = {
        "brier": weight @ (pred - truth) ** 2,
        "forecast_rate": p_bar,
        "observed_rate": y_bar,
        "bias_squared": (p_bar - y_bar) ** 2,
        "prediction_variance": weight @ (p_centered**2),
        "outcome_variance": weight @ (y_centered**2),
        "negative_twice_covariance": -2 * cov,
    }
    if (
        abs(
            row["brier"]
            - sum(
                row[k]
                for k in (
                    "bias_squared",
                    "prediction_variance",
                    "outcome_variance",
                    "negative_twice_covariance",
                )
            )
        )
        > 1e-10
    ):
        raise ValueError("Brier decomposition identity failed")
    return {k: float(v) for k, v in row.items()}


def digest_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def review(primary, followup, out):
    e = pd.read_csv(primary / "source/early.csv")
    raw = pd.read_csv(primary / "source/held.csv")
    f = e.merge(raw, on="id", validate="one_to_one", sort=False)
    score = json.loads((followup / "scores.json").read_text())
    b0 = json.loads((primary / "f44_joint_numeric_seal.json").read_text())
    b1 = json.loads((followup / "f50_joint_numeric_seal.json").read_text())
    if (
        b0["files"]["forecasts.npz"] != digest_file(primary / "forecasts.npz")
        or b1["files"][followup.name + "/forecasts.npz"]
        != digest_file(followup / "forecasts.npz")
        or score["held_sha256"] != digest_file(primary / "source/held.csv")
        or score["numeric_seal_sha256"]
        != digest_file(followup / "f50_joint_numeric_seal.json")
        or score["original_seal_sha256"]
        != digest_file(primary / "f44_joint_numeric_seal.json")
    ):
        raise ValueError("Different scientific cutoff")
    names = []
    banks = []
    for path in (primary / "forecasts.npz", followup / "forecasts.npz"):
        with np.load(path, allow_pickle=False) as z:
            if z["ids"].tolist() != f.id.tolist() or z["targets"].tolist() != [
                "original",
                "position",
            ]:
                raise ValueError("Different physical cells or endpoints")
            prefix = "F50/" if path.parent == followup else ""
            names.extend(prefix + name for name in z["names"].tolist())
            banks.append(z["probs"])
    preds = np.concatenate(banks)
    output = {
        "descriptive_after_release": True,
        "inputs": {
            "physical": score["held_sha256"],
            "F44": score["original_seal_sha256"],
            "F50": score["numeric_seal_sha256"],
        },
        "sites": {},
    }
    for site, index in f.groupby("site").indices.items():
        local = f.iloc[index].reset_index(drop=True)
        weight = physical_weights(local)
        groups = {
            "all": np.ones(len(local), bool),
            "field_imaged": local.field_imaged.eq(1).to_numpy(),
            "recording_ended": local.after_field_end.eq(1).to_numpy(),
            "within_40um_neighbor": local.neighbors_40um.gt(0).to_numpy(),
            "no_neighbor_in_40um": local.neighbors_40um.eq(0).to_numpy(),
            "all_recent_reciprocal": local.recent_matching_fraction.eq(1).to_numpy(),
            "any_recent_mismatch": local.recent_matching_fraction.lt(1).to_numpy(),
        }
        site_report = {}
        for k, endpoint in enumerate(("original", "position")):
            truth = local[endpoint].to_numpy(float)
            best = score["panels"][site][endpoint + "/all"]["Brier"]["point_best"]
            methods = {
                "native": b0["nominee"],
                "blend": score["nominee"],
                "drop_physical": "F50/drop_physical_component/half_local",
                "winner": best,
            }
            main = {}
            for role, n in methods.items():
                main[role] = components(preds[names.index(n), index, k], truth, weight)
            published = {
                n: v
                for n, v in score["panels"][site][endpoint + "/all"]["Brier"]["ranking"]
            }
            if any(
                abs(main[r]["brier"] - published[n]) > 1e-10 for r, n in methods.items()
            ):
                raise ValueError(
                    "Decomposition disagrees with official original full-field score"
                )
            subsets = {}
            for label, selected in groups.items():
                if not selected.any():
                    continue
                sw = weight[selected]
                influence = sw.sum()
                sub = {
                    "cells": int(selected.sum()),
                    "date_count": local.loc[selected, "date"].nunique(),
                    "fraction_of_primary_weight": float(influence),
                }
                for r, n in methods.items():
                    sub[r] = components(
                        preds[names.index(n), index[selected], k],
                        truth[selected],
                        sw / influence,
                    )
                sub["contribution_to_blend_excess_vs_winner"] = float(
                    influence * (sub["blend"]["brier"] - sub["winner"]["brier"])
                )
                subsets[label] = sub
            site_report[endpoint] = {
                "methods": methods,
                "components": main,
                "subsets": subsets,
            }
        output["sites"][site] = site_report
    out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("primary", type=Path)
    cli.add_argument("followup", type=Path)
    cli.add_argument("out", type=Path)
    review(**vars(cli.parse_args()))
