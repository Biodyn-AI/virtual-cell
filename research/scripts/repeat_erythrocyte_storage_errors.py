"""Explain errors in the released weekly assay, using physical donor units."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_source import digest


def signed_movements(first, second, end, early_days, late_days):
    """Report glucose disappearance and lactate appearance as positive mM/day."""
    direction = np.array([-1.0, 1.0])
    early = direction * (second - first) / np.asarray(early_days)
    late = direction * (end - second) / np.asarray(late_days)
    return early, late


def absolute_error_components(error):
    # The gap to |mean error| measures cancellation between opposing donor errors.
    # This identity makes no assumptions about a probability model for donors.
    mean = error.mean(axis=0)
    mae = np.abs(error).mean(axis=0)
    return {
        "signed_bias": mean.tolist(),
        "mean_absolute_error": mae.tolist(),
        "opposing_individual_errors": (mae - np.abs(mean)).tolist(),
    }


def diagnose(source, model):
    scores = json.loads((model / "scores.json").read_text())
    if scores["seal_sha256"] != digest(model / "f51_joint_numeric_seal.json"):
        raise ValueError("Invalid released forecast seal")
    if scores["held_sha256"] != digest(source / "held.csv"):
        raise ValueError("Different physical outcomes")
    with np.load(model / "forecasts.npz", allow_pickle=False) as bank:
        ids = bank["ids"].tolist()
        names = bank["names"].tolist()
        forecasts = bank["values"]
    early = pd.read_csv(source / "early.csv").set_index("id").loc[ids]
    held = pd.read_csv(source / "held.csv").set_index("id").loc[ids]
    panels = {}
    for site, donors in early.groupby("site"):
        donor_ids = donors.index
        first = donors[["glucose1", "lactate1"]].to_numpy()
        second = donors[["glucose2", "lactate2"]].to_numpy()
        observed = held.loc[donor_ids, ["glucose3", "lactate3"]].to_numpy()
        elapsed = (donors["day2"] - donors["day1"]).to_numpy()[:, None]
        horizon = (donors["requested_day"] - donors["day2"]).to_numpy()[:, None]
        initial, actual = signed_movements(first, second, observed, elapsed, horizon)
        methods = [
            scores["nominee"],
            "kinetic_chosen",
            "empirical_chosen",
            "without_coupling_blended",
            "damped/g1/l1",
            scores["panels"][site]["joint"]["distinct"]["best"],
        ]
        panel = {
            "donors": len(donors),
            "initial_mean_mM_per_day": initial.mean(axis=0).tolist(),
            "observed_next_mean_mM_per_day": actual.mean(axis=0).tolist(),
            "initial_ratio_of_mean_rates": float(
                initial[:, 1].mean() / initial[:, 0].mean()
            ),
            "observed_ratio_of_mean_rates": float(
                actual[:, 1].mean() / actual[:, 0].mean()
            ),
            "methods": {},
        }
        for name in dict.fromkeys(methods):
            predicted = forecasts[names.index(name), early.index.get_indexer(donor_ids)]
            _, movement = signed_movements(first, second, predicted, elapsed, horizon)
            parts = absolute_error_components(predicted - observed)
            parts["predicted_mean_mM_per_day"] = movement.mean(axis=0).tolist()
            parts["ratio_of_mean_rates"] = float(
                movement[:, 1].mean() / movement[:, 0].mean()
            )
            parts["slower_than_observed_donors"] = (
                (movement < actual).sum(axis=0).tolist()
            )
            panel["methods"][name] = parts
        published = scores["panels"][site]["joint"]["nominee_MAE"]
        recovered = np.mean(panel["methods"][scores["nominee"]]["mean_absolute_error"])
        if not np.isclose(published, recovered, rtol=0, atol=1e-12):
            raise ValueError(
                "Donor assay errors disagree with the original released score"
            )
        panels[site] = panel
    return {
        "seal": scores["seal_sha256"],
        "nominee": scores["nominee"],
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.source, args.model), allow_nan=False, indent=2))
