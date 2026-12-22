"""Fit shrinkage of measured individual rates and compare on historical institutions."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_dense_growth import CLOCKS, historical_institution, trajectories
from repeat_dense_growth_ablate import treatments
from repeat_density_growth_fit import density_rules


def rates(frame):
    results = {}
    for _, indices in frame.groupby(["site", "plate", "line", "state"]).indices.items():
        counts = frame.iloc[indices][CLOCKS].to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Invalid measured early trajectory")
        x = np.log2(counts + 1)
        changes = np.diff(x, axis=1)
        recent = x[:, 4] - x[:, 2]
        # Delta-method variance for a log2(N+1) count contrast, including a one-count floor.
        individual_noise = (1 / (counts[:, 4] + 1) + 1 / (counts[:, 2] + 1)) / np.log(
            2
        ) ** 2
        scatter = (1.4826 * np.median(abs(recent - np.median(recent)))) ** 2
        between = max(0.0, scatter - np.median(individual_noise))
        precision = between / (between + individual_noise)
        # First and last increments use disjoint clocks. Avoid a shared-midpoint induced negative covariance.
        a = changes[:, 0] - np.mean(changes[:, 0])
        b = changes[:, 3] - np.mean(changes[:, 3])
        den = np.sqrt(np.dot(a, a) * np.dot(b, b))
        agreement = np.clip(np.dot(a, b) / den, 0, 1) if den > 1e-12 else 0
        for label, population in (
            ("median_log", np.median(x, axis=0)),
            ("pooled_count", np.log2(counts.mean(axis=0) + 1)),
        ):
            last = population[4] - population[2]
            accel = last - (population[2] - population[0])
            residual = x - population
            for kind, slope in (
                ("recent", residual[:, 4] - residual[:, 2]),
                ("linear", residual @ np.arange(-2, 3) / 5),
            ):
                for reliability, weight in (
                    ("count_noise", precision),
                    ("agreement", agreement),
                    ("half", 0.5),
                    ("pooled", 0.0),
                ):
                    for gain in (0, 0.25):
                        name = f"variance/{label}/{kind}/{reliability}/{gain}"
                        curve = results.setdefault(name, np.full(len(frame), np.nan))
                        curve[indices] = last + gain * accel + weight * slope
    return results


def history(frame):
    zero = frame.loc[frame.dose.eq(0)].copy()
    keys = ["site", "plate", "acquisition", "line", "well"]
    if zero.duplicated(keys).any():
        raise ValueError("Repeated physical historical control")
    zero["state"] = zero.background.fillna("original")
    # Three Nyman original experiments share a sheet-level plate label; keep their true acquisition separate.
    zero["plate"] = zero.plate.astype(str) + "|" + zero.acquisition.astype(str)
    institution_scores = {}
    roster = {}
    for site, part in zero.groupby("site", sort=True):
        g = part.reset_index(drop=True)
        trials = rates(g)
        actual = np.log2((g.count72.to_numpy() + 1) / (g.count48.to_numpy() + 1))
        classical, _ = trajectories(g)
        treated = treatments(g)
        quarter = classical["last_day"].copy()
        x = np.log2(g[CLOCKS].to_numpy() + 1)
        for _, idx in g.groupby(["site", "plate", "line"]).indices.items():
            curve = x[idx]
            quarter[idx] += 0.25 * np.median(
                curve[:, 4] - 2 * curve[:, 2] + curve[:, 0]
            )
        refs = {
            k: classical[k]
            for k in (
                "last_day",
                "last_12h",
                "zero",
                "logistic/shared_hindcast",
                "logistic/individual_hindcast",
            )
            if k in classical
        }
        refs["persistence"] = np.zeros(len(g))
        refs["old/kinetic_component"] = (
            classical["peer/logistic/shared_hindcast"]
            + treated["transient/drug_state_shrunk"]
        ) / 2
        refs["old/quarter"] = quarter
        refs.update(density_rules(g))
        ordered = [*trials, *refs]
        loss = pd.DataFrame(
            {
                k: abs(np.maximum(v, -np.log2(g.count48.to_numpy() + 1)) - actual)
                for k, v in {**trials, **refs}.items()
            }
        )
        per_plate = (
            loss.assign(plate=g.plate, line=g.line, state=g.state)
            .groupby(["plate", "line", "state"])
            .mean()
            .groupby("plate")
            .mean()
            .mean()
        )
        institution_scores.setdefault(historical_institution(site), []).append(
            per_plate[ordered].to_numpy()
        )
        roster[site] = {
            "wells": len(g),
            "physical_acquisitions": int(g.plate.nunique()),
        }
    institutions = sorted(institution_scores)
    scores = np.array([np.mean(institution_scores[n], axis=0) for n in institutions])
    n = len(trials)
    ratios = scores[:, :n] / scores[:, n:].min(axis=1, keepdims=True)

    def pick(r):
        return min(range(n), key=lambda j: (r[:, j].max(), r[:, j].mean(), j))

    nominee = pick(ratios)
    nested = {}
    for row, name in enumerate(institutions):
        j = pick(np.delete(ratios, row, axis=0))
        nested[name] = {"selected": ordered[j], "held_ratio": float(ratios[row, j])}
    return {
        "source_roster": roster,
        "institutions": institutions,
        "primary_comparators": list(refs),
        "candidates": list(trials),
        "fixed_choice": ordered[nominee],
        "ratios_to_best": dict(zip(institutions, ratios[:, nominee].tolist())),
        "nested": nested,
        "mae": {
            k: dict(zip(ordered, v.tolist())) for k, v in zip(institutions, scores)
        },
        "external_progression_qualified": bool(np.all(ratios[:, nominee] < 1)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("historical", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    result = history(pd.read_csv(a.historical, float_precision="round_trip"))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
