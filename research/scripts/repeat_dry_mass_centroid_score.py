"""Score frozen forecasts under original-track and mass-blind spatial target assignments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_forecast import physical_weights
from repeat_dry_mass_gate import require_chronological_receipt
from repeat_dry_mass_score import digest, exact_date_margins


def identification_sets(author, centroid, same):
    a = np.isfinite(author) & (author > 0)
    c = np.isfinite(centroid) & (centroid > 0)
    changed = a & c & ~same
    return {
        "original_author": (a, author),
        "independent_centroid": (c, centroid),
        "same_detection": (a & c & same, author),
        "discordant_both_author": (changed, author),
        "discordant_both_centroid": (changed, centroid),
        "centroid_only": (c & ~a, centroid),
        "original_only": (a & ~c, author),
    }


def compare(frame, mask, mass, forecasts, names, candidate, alpha):
    selected = np.flatnonzero(mask)
    if not len(selected):
        return {"physical_cells": 0}
    population = frame.iloc[selected]
    growth = np.log2(mass[selected] / population.mass4.to_numpy())
    by_date = []
    for local in population.groupby("acquisition", sort=True).indices.values():
        w = physical_weights(population.iloc[local])
        mean = np.zeros(len(names))
        for start in range(0, len(local), 512):
            rows = local[start : start + 512]
            mean += w[start : start + 512] @ abs(
                forecasts[selected[rows]] - growth[rows, None]
            )
        by_date.append(mean)
    date_loss = np.stack(by_date)
    mae = date_loss.mean(axis=0)
    candidate_idx = names.index(candidate)
    other = np.flatnonzero(np.arange(len(names)) != candidate_idx)
    strongest = other[np.argmin(mae[other])]
    return {
        "physical_cells": len(selected),
        "culture_dates": len(by_date),
        "candidate_mae": float(mae[candidate_idx]),
        "strongest_other": names[strongest],
        "strongest_mae": float(mae[strongest]),
        "strongest_margin": float(mae[strongest] - mae[candidate_idx]),
        "rank": 1 + int((mae < mae[candidate_idx] - 1e-12).sum()),
        "date_uncertainty": exact_date_margins(date_loss, candidate_idx, alpha),
        "all_method_mae": dict(zip(names, mae.tolist(), strict=True)),
    }


def score(source, model, site="Utah", arm="untreated"):
    seal = model / "joint_seal.json"
    require_chronological_receipt(seal, arm, "Utah" if arm == "untreated" else "Brno")
    if site == "Utah" and arm != "untreated":
        raise ValueError("Utah participated only in the untreated comparison")
    frozen = json.loads(seal.read_text())
    folder = source / site
    proof = folder / (
        "physical_release.json" if site == "Utah" else f"{arm}_centroid_release.json"
    )
    physical = json.loads(proof.read_text())
    path = folder / (
        "held_outcomes.csv" if site == "Utah" else f"{arm}_centroid_outcomes.csv"
    )
    if physical["joint_seal_sha256"] != digest(seal) or physical[
        "future_sha256"
    ] != digest(path):
        raise ValueError(
            "Mass-blind targets are not attached to this two-site forecast"
        )
    rel, checksum = frozen["forecast_banks_sha256"][site]
    if digest(model / rel) != checksum:
        raise ValueError(f"{site} forecast changed")
    with np.load(model / rel) as bank:
        ids = bank["ids"].tolist()
        names = bank["names"].tolist()
        forecasts = bank["values"]
    native = pd.read_csv(
        folder / "early.csv",
        usecols=["track_id", "acquisition", "field", "well", "lineage", "mass4"],
    ).set_index("track_id")
    truth = pd.read_csv(path).set_index("track_id")
    if (
        len(set(ids)) != len(ids)
        or set(truth.index) != set(ids)
        or not truth.index.is_unique
    ):
        raise ValueError(
            "Re-linked numeric cohort differs from the original frozen roster"
        )
    frame = native.loc[ids].reset_index()
    # The issuing pipeline defines lineage inside its physical microscopy field.
    frame["lineage"] = frame.field.astype(str) + "/" + frame.lineage.astype(str)
    target = truth.loc[ids]
    a = target.mass_at_4h.to_numpy()
    c = target.centroid_mass_at_4h.to_numpy()
    same = target.same_native_detection.eq(1).to_numpy()
    strata = identification_sets(a, c, same)
    both = np.isfinite(a) & (a > 0) & np.isfinite(c) & (c > 0)
    return {
        "joint_seal_sha256": digest(seal),
        "source_release_sha256": digest(proof),
        "method_count": len(names),
        "enrolled": len(ids),
        "both_positive": int(both.sum()),
        "same_detection_among_both_positive": float(np.mean(same[both]))
        if both.any()
        else None,
        "panels": {
            k: compare(
                frame,
                mask,
                mass,
                forecasts,
                names,
                frozen["nominee"],
                frozen["family_alpha"],
            )
            for k, (mask, mass) in strata.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--site", choices=("Utah", "York"), default="Utah")
    p.add_argument("--arm", choices=("treated", "untreated"), default="untreated")
    args = p.parse_args()
    print(
        json.dumps(
            score(args.source, args.model, args.site, args.arm),
            indent=2,
            allow_nan=False,
        )
    )
