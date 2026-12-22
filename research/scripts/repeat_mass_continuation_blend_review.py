"""Reconstruct every F50 forecast from base probabilities and recheck all physical-date errors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from repeat_mass_continuation_blend_seal import validate
from repeat_mass_continuation_seal import digest


def reconstruct(method, mixtures, base_names, base, sites, physical):
    swapped = method.startswith("replace_physical_")
    key = "physical_plus_empirical/half_local" if swapped else method
    predicted = np.zeros(len(sites))
    for site, components in mixtures[key].items():
        rows = np.flatnonzero(sites == site)
        if abs(sum(components.values()) - 1) > 1e-10 or min(components.values()) < 0:
            raise ValueError("Invalid mixing weights")
        for component, weight in components.items():
            if swapped and component == physical:
                term = method.split("/")[0].removeprefix("replace_physical_")
                component = "all_landmarks/ablation/without_" + term
            predicted[rows] += weight * base[base_names.index(component), rows]
    return predicted


def review(original, folder):
    auth = digest(folder / "f50_joint_numeric_seal.json")
    reg = validate(original, folder, auth)
    old_auth = digest(original / "f44_joint_numeric_seal.json")
    raw = json.loads((original / "independent_replay.json").read_text())
    scored = json.loads((folder / "scores.json").read_text())
    if (
        raw["seal_sha256"] != old_auth
        or scored["original_seal_sha256"] != old_auth
        or scored["numeric_seal_sha256"] != auth
    ):
        raise ValueError("Different numerical or physical issue")
    with (original / "source/early.csv").open() as stream:
        source = list(csv.DictReader(stream))
    with (original / "source/held.csv").open() as stream:
        labels = {r["id"]: r for r in csv.DictReader(stream)}
    cohorts = {
        k: np.array([r[k] for r in source]) for k in ("site", "date", "drug", "well")
    }
    mixtures = json.loads((folder / "weights.json").read_text())
    physical = json.loads((original / "selection.json").read_text())["nominee"]
    checked = {}
    with (
        np.load(original / "parts/classical.npz") as base,
        np.load(folder / "forecasts.npz") as new,
        np.load(original / "forecasts.npz") as old,
    ):
        ids = [r["id"] for r in source]
        if any(z["ids"].tolist() != ids for z in (new, base, old)):
            raise ValueError("Physical cells differ")
        full = old["probs"]
        added = new["probs"]
        all_names = old["names"].tolist() + ["F50/" + n for n in new["names"]]
        for j, target in enumerate(new["targets"]):
            errors = []
            native = base["probs"][:, :, j]
            for name, saved in zip(new["names"], added[:, :, j]):
                manual = reconstruct(
                    name,
                    mixtures[target],
                    base["names"].tolist(),
                    native,
                    cohorts["site"],
                    physical,
                )
                errors.append(float(np.max(abs(manual - saved))))
            if max(errors) > 1e-11:
                raise ValueError("Additional forecast differs from its fitted weights")
            y = np.array([int(labels[i][target]) for i in ids])
            loss = (np.concatenate([full[:, :, j], added[:, :, j]]) - y) ** 2
            max_error = 0.0
            for site in np.unique(cohorts["site"]):
                group = cohorts["site"] == site
                score = scored["panels"][site][target + "/all"]["Brier"]
                for date in score["dates"]:
                    culture = group & (cohorts["date"] == date)
                    by_drug = []
                    for drug in np.unique(cohorts["drug"][culture]):
                        block = culture & (cohorts["drug"] == drug)
                        wells = np.unique(cohorts["well"][block])
                        by_drug.append(
                            np.mean(
                                [
                                    loss[:, block & (cohorts["well"] == w)].mean(1)
                                    for w in wells
                                ],
                                axis=0,
                            )
                        )
                    values = np.mean(by_drug, axis=0)
                    recorded = [score["date_losses"][date][name] for name in all_names]
                    max_error = max(max_error, float(np.max(np.abs(values - recorded))))
            if max_error > 1e-12:
                raise ValueError("Complete physically weighted losses differ")
            checked[str(target)] = {
                "maximum_forecast_weight_residual": max(errors),
                "maximum_date_Brier_residual": max_error,
            }
    return {
        "F50_sha256": auth,
        "F44_sha256": old_auth,
        "independent_raw_source_review_sha256": digest(
            original / "independent_replay.json"
        ),
        "physical_cells": len(source),
        "combined_methods": len(all_names),
        "additional_methods": reg["methods"],
        "checked": checked,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("folder", type=Path)
    print(json.dumps(review(**vars(cli.parse_args())), indent=2, sort_keys=True))
