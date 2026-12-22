"""Predict a 72-hour group nuclear count using the frozen early-repeat growth rule."""

import argparse
import sys
from pathlib import Path

import numpy as np
from repeat_growth_replicate import issue, load_early
from repeat_sparse_growth_seal import KEYS


def predict(physical):
    required = {*KEYS, "acquisition", "well", "background", "count24", "count48"}
    missing = required - set(physical)
    if missing:
        raise ValueError("Missing early source fields: " + ", ".join(sorted(missing)))
    if not np.isfinite(physical.dose).all() or (physical.dose < 0).any():
        raise ValueError("The dose must be finite and nonnegative")
    rates = issue(physical)
    centers = physical.groupby(list(KEYS), as_index=False)[
        ["count24", "count48"]
    ].mean()
    out = centers.merge(
        rates[[*KEYS, "gate_peer", "repeat_runs", "technical_wells", "has_vehicle"]],
        on=list(KEYS),
        validate="one_to_one",
    )
    out = out.rename(
        columns={
            "gate_peer": "forecast_log2_change",
            "repeat_runs": "independent_acquisition_count",
        }
    )
    out["forecast_count72"] = np.maximum(
        0, (out.count48 + 1) * np.exp2(out.forecast_log2_change) - 1
    )
    if not np.isfinite(out[["forecast_log2_change", "forecast_count72"]]).all().all():
        raise ValueError("Nonfinite forecast")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "early_table",
        type=Path,
        help="CSV with site, plate, line, drug, dose, acquisition, well, count24 and count48. Supply background for distinct treatment contexts.",
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    o = predict(load_early(a.early_table))
    if a.output:
        with a.output.open("x") as stream:
            o.to_csv(stream, index=False)
    else:
        o.to_csv(sys.stdout, index=False)
