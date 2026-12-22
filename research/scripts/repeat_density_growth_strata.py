"""Describe held untreated count errors by physical seeding and genuinely observed declines."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_density_growth_score import ALPHA, NOMINEES, acquisition_losses
from repeat_density_growth_source import digest

DISPLAY = (
    *NOMINEES,
    "last_day",
    "legacy/f20/individual_well",
    "legacy/f21/plate_and_density",
    "density/percapita_constant",
)


COMPONENTS = (
    "no_capacity",
    "no_transient",
    "no_physical_pool",
    "matched_no_kinetics",
    "shape_only",
    "without_local_supervision",
    "local_landmark_only",
)


def component_bounds(per_date):
    n = len(per_date)
    indices = np.asarray(list(itertools.product(range(n), repeat=n)))
    draws = per_date[indices].mean(axis=1)
    adjusted = ALPHA / (len(COMPONENTS) * 2)
    lo, lower95, upper95 = np.quantile(
        draws, (adjusted, 0.025, 0.975), method="inverted_cdf"
    )
    return {
        "gain": float(per_date.mean()),
        "adjusted_lower": float(lo),
        "lower95": float(lower95),
        "upper95": float(upper95),
        "ordered_date_draws": len(draws),
    }


def decline_counts(earlier, observed, forecast):
    eligible = earlier > 0
    actual = eligible & (observed <= earlier / 2)
    predicted = eligible & (forecast <= earlier / 2)
    return {
        "eligible": int(eligible.sum()),
        "actual": int(actual.sum()),
        "predicted": int(predicted.sum()),
        "true_positive": int((actual & predicted).sum()),
        "false_positive": int((~actual & predicted).sum()),
        "false_negative": int((actual & ~predicted).sum()),
    }


def strata(frame):
    for state in sorted(frame.state.unique()):
        yield "seed/" + state, frame.state.eq(state).to_numpy()
    earlier = frame.count48.to_numpy()
    later = frame.count72.to_numpy()
    yield "status48/empty", earlier == 0
    yield "status48/nonempty", earlier > 0
    yield "outcome/zero72", later == 0
    yield "outcome/halved", (earlier > 0) & (later <= earlier / 2)
    yield "outcome/other", ~((earlier > 0) & (later <= earlier / 2))


def review(stage):
    receipt = json.loads((stage / "physical_release.json").read_text())
    seal = json.loads((stage / "joint_numeric_seal.json").read_text())
    if (
        digest(stage / "forecasts.npz") != seal["files"]["forecasts.npz"]
        or digest(stage / "joint_numeric_seal.json") != receipt["joint_sha256"]
        or digest(stage / "physical_truth.csv") != receipt["truth_sha256"]
    ):
        raise ValueError("Held observations or sealed predictions changed")
    g = pd.read_csv(stage / "early_physical.csv").merge(
        pd.read_csv(stage / "physical_truth.csv"), on="group_id", validate="one_to_one"
    )
    with np.load(stage / "forecasts.npz") as bank:
        if bank["group_id"].tolist() != g.group_id.tolist():
            raise ValueError("Different physical forecast order")
        names = bank["names"].tolist()
        change, counts = bank["values"], bank["counts"]
    sites = {}
    for site, registered in g.groupby("site"):
        q = registered[registered.count72.notna()]
        early = q.count48.to_numpy()
        late = q.count72.to_numpy()
        target = np.log2((late + 1) / (early + 1))
        errors = abs(change[:, q.index].T - target[:, None])
        # Each subgroup retains the official date/plate/seed weighting among the eligible wells.
        per_date = acquisition_losses(q, errors)[1]
        point_best = names[int(per_date.mean(axis=0).argmin())]
        displayed = list(dict.fromkeys([*DISPLAY, point_best]))
        scores = {}
        for label, mask in strata(q):
            if mask.any():
                point = acquisition_losses(q[mask], errors[mask])[1].mean(axis=0)
                best = int(point.argmin())
                scores[label] = {
                    "wells": int(mask.sum()),
                    "dates": int(q[mask].acquisition.nunique()),
                    "strongest": names[best],
                    "strongest_mae": float(point[best]),
                    "mae": {
                        method: float(point[names.index(method)])
                        for method in displayed
                    },
                }
        original = names.index(NOMINEES[0])
        count_date = acquisition_losses(q, abs(counts[:, q.index].T - late[:, None]))[1]
        components = {}
        for label in COMPONENTS:
            removed = names.index(NOMINEES[0] + "/" + label)
            components[label] = {
                scale: component_bounds(by_date[:, removed] - by_date[:, original])
                for scale, by_date in (
                    ("log_change", per_date),
                    ("absolute_count", count_date),
                )
            }
        sites[site] = {
            "issued": len(registered),
            "measured": len(q),
            "strongest_overall": point_best,
            "fusion_component_gains": components,
            "halving": {
                method: decline_counts(
                    early, late, counts[names.index(method), q.index]
                )
                for method in displayed
            },
            "strata": scores,
        }
    result = {
        "study": 28,
        "joint_forecast_sha256": receipt["joint_sha256"],
        "source_sha256": receipt["truth_sha256"],
        "sites": sites,
        "interpretation": "Descriptive. Outcome strata use measured 72-hour values only after release.",
    }
    (stage / "diagnostics/strata.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    print(review(cli.parse_args().stage)["study"])
