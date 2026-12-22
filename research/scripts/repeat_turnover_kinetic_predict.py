"""Forecast the old protein fraction using an early pulse-label panel with incomplete isotope detection."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_turnover_censoring import channel_features


def predict_table(table, early_hours, forecast_hours):
    if (
        not np.isfinite([early_hours, forecast_hours]).all()
        or early_hours <= 0
        or forecast_hours < early_hours
    ):
        raise ValueError(
            "Specify positive early hours and a forecast time at or after the early observation"
        )
    required = ["gene", "sample", "old_fraction", "old_intensity", "new_intensity"]
    if not set(required).issubset(table):
        raise ValueError(f"Expected columns {required}")
    if (
        table.empty
        or table[["gene", "sample"]].isna().any().any()
        or table.duplicated(["gene", "sample"]).any()
    ):
        raise ValueError("Supply one row per identified gene and physical sample")
    numeric = table[required[2:]].apply(pd.to_numeric, errors="raise")
    if (
        np.isinf(numeric.to_numpy()).any()
        or ((numeric["old_fraction"] < 0) | (numeric["old_fraction"] > 1)).any()
        or (numeric[required[3:]] < 0).any().any()
    ):
        raise ValueError(
            "Fractions must be in [0,1] and intensities nonnegative; leave unmeasured entries empty"
        )
    order = (
        table[["gene", "sample"]]
        .join(numeric)
        .pivot(index="gene", columns="sample", values=required[2:])
    )
    early, old, new = [order[key].to_numpy(dtype=float) for key in required[2:]]
    measured = np.isfinite(early).sum(1)
    if not measured.all():
        raise ValueError(
            "Each requested gene needs at least one reported early isotope fraction"
        )
    _, corrected = channel_features(early, old, new)
    return pd.DataFrame(
        {
            "gene": order.index,
            "observed_early_samples": measured,
            "mean_measured_early_fraction": np.nanmean(early, axis=1),
            "channel_adjusted_early_fraction": corrected,
            "forecast_old_fraction": corrected ** (forecast_hours / early_hours),
        }
    ).reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "early_panel",
        type=Path,
        help="CSV columns: gene, sample, old_fraction, old_intensity, new_intensity",
    )
    p.add_argument("--early-hours", required=True, type=float)
    p.add_argument("--forecast-hours", required=True, type=float)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    frame = predict_table(
        pd.read_csv(a.early_panel, dtype={"gene": str, "sample": str}),
        a.early_hours,
        a.forecast_hours,
    )
    if a.output is None:
        print(frame.to_csv(index=False), end="")
    else:
        with a.output.open("x") as stream:
            frame.to_csv(stream, index=False)
