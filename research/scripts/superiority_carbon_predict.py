"""Forecast a new isotope time series or use a saved historical tracer panel."""

import argparse
import json
from pathlib import Path
import numpy as np
from superiority_carbon_slowdown import relaxation
from superiority_carbon_kinetics import extrapolators


def predict(case, history=None, task=None):
    if history is None:
        times, observed, future = (
            case["minutes"],
            case["fractions"],
            case["future_minutes"],
        )
        predictions = extrapolators(times, observed, future)
        predictions["relaxation"] = relaxation(times, observed, future)
        return {name: x.tolist() for name, x in predictions.items()}
    from superiority_carbon_study import PANELS
    from superiority_carbon import forecast_bank, stack_for_profiles

    blocks = PANELS[task][1]
    if set(case) != set(blocks):
        raise ValueError(f"Expected fractions for {list(blocks)}")
    rows = []
    for name, region in blocks.items():
        row = np.asarray(case[name], dtype=float)
        if (
            row.shape != (region.stop - region.start,)
            or not np.isfinite(row).all()
            or row.min() < 0
            or not np.isclose(row.sum(), 1)
        ):
            raise ValueError(f"Invalid mass fractions for {name}")
        rows.append(row)
    query = np.concatenate(rows)[None, :]
    with np.load(history) as training:
        fit = json.loads(training["fit_json"].item())
        variants, _ = forecast_bank(
            training["x"], training["y"], training["groups"], query, blocks
        )
    bank = {name: variants[name, setting] for name, setting in fit["settings"].items()}
    # A numerical optimizer can choose different weights among nearly tied
    # fits on another platform. The archived solution defines this model.
    for name, mixture in fit["weights"].items():
        members = np.stack([bank[method] for method in mixture["members"]])
        bank[name] = stack_for_profiles(members, mixture["weights"], blocks)
    return {
        method: {name: v[0, region].tolist() for name, region in blocks.items()}
        for method, v in bank.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("--history", type=Path)
    p.add_argument("--panel", choices=("glucose", "glutamine", "amino", "compartment"))
    a = p.parse_args()
    if bool(a.history) != bool(a.panel):
        p.error("Supply both --history and --panel for a historical fit")
    print(
        json.dumps(
            predict(json.loads(a.case.read_text()), a.history, a.panel), allow_nan=False
        )
    )
