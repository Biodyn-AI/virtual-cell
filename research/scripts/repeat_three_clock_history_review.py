"""Reconcile the historical cross-laboratory tradeoff before exposure to either receiving endpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_three_clock_growth import date_weights, rates


def review(stage):
    record = json.loads((stage / "nomination.json").read_text())
    with (
        np.load(stage / "historical_arrays.npz") as inputs,
        np.load(stage / "historical_oof.npz") as bank,
    ):
        x, y, sites, dates = (inputs[k] for k in ("X", "y", "sites", "dates"))
        values = {
            **rates(x),
            **dict(zip(bank["names"].tolist(), bank["values"].T, strict=True)),
        }
        panels = []
        for site in np.unique(sites):
            chosen = record["nested"][site]["selected"]
            select = sites == site
            w = date_weights(sites[select], dates[select])
            predictive = (
                chosen["weight"] * values[chosen["kinetic"]]
                + (1 - chosen["weight"]) * values[chosen["generic"]]
            )
            mae = float(np.abs(predictive[select] - y[select]) @ w)
            if abs(mae - record["nested"][site]["selected_mae"]) > 1e-10:
                raise ValueError("Nested choice reconstruction differs")
            rivals = {
                n: float(np.abs(a[select] - y[select]) @ w) for n, a in values.items()
            }
            record["nominee"]
            panels.append(
                {
                    "site": str(site),
                    "rows": int(select.sum()),
                    "physical_dates_or_plates": len(np.unique(dates[select])),
                    "nested_case_mae": mae,
                    "unselected_recent_rate": rivals["standard/log_recent"],
                    "unselected_hourly_hold": rivals["standard/hold"],
                    "matched_generic_blend_mae": record["nested"][site]["generic_mae"],
                    "selected_settings": chosen,
                    "oracle_best_within_site": min(rivals, key=rivals.get),
                    "oracle_mae": min(rivals.values()),
                }
            )
    result = {
        "nested": panels,
        "selected_lower_than_recent_sites": sum(
            v["nested_case_mae"] < v["unselected_recent_rate"] - 1e-12 for v in panels
        ),
        "selected_lower_than_generic_sites": sum(
            v["nested_case_mae"] < v["matched_generic_blend_mae"] - 1e-12
            for v in panels
        ),
        "mean_nested_mae": float(np.mean([v["nested_case_mae"] for v in panels])),
        "mean_recent_mae": float(
            np.mean([v["unselected_recent_rate"] for v in panels])
        ),
        "mean_generic_blend_mae": float(
            np.mean([v["matched_generic_blend_mae"] for v in panels])
        ),
        "held_institutions": len(panels),
        "historical_observations": sum(v["rows"] for v in panels),
    }
    (stage / "historical_independent_fold_review.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    print({k: v for k, v in review(cli.parse_args().stage).items() if k != "nested"})
