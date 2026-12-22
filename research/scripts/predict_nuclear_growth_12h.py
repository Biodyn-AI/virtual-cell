"""Forecast a 36-hour nuclear count from hourly, untreated-culture counts through 24 hours."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_native_growth_history import denoised, features
from repeat_native_growth_model import issue

KEYS = ["site", "acquisition", "line", "well"]


def predict(observations):
    if set(observations) != {*KEYS, "hour", "count"}:
        raise ValueError("Provide site, acquisition, line, well, hour and count")
    if (
        observations[KEYS].isna().any().any()
        or observations[KEYS]
        .astype(str)
        .apply(lambda s: s.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("Every physical identifier must be supplied")
    if (
        observations.empty
        or set(observations.hour) != set(range(25))
        or observations.duplicated([*KEYS, "hour"]).any()
    ):
        raise ValueError(
            "Exactly one original count per well at hours 0 through 24 is required"
        )
    table = observations.pivot(index=KEYS, columns="hour", values="count")
    if not np.isfinite(table).all().all() or (table < 0).any().any():
        raise ValueError("Each well requires 25 finite nonnegative cell counts")
    result = []
    for _, subset in table.reset_index().groupby("site", sort=False):
        dates = subset.acquisition.to_numpy(str)
        lines = subset.line.to_numpy(str)
        counts = subset[list(range(25))].to_numpy(float)
        native, _ = issue(counts, dates, lines)
        kinetic = native["adaptive/capacity_plus_calibrated_drift"]
        # The nine-institution historical selection chose tau=0.24 and zero residual offset.
        x = features(counts[:, [0, 12, 24]], dates, lines)
        historical = np.maximum(-np.log2(counts[:, -1] + 1), denoised(x, 0.24))
        output = subset[KEYS].copy()
        output["count24"] = counts[:, -1]
        for name, change in (("kinetic", kinetic), ("count_noise", historical)):
            output[name + "_log2_change"] = change
            output[name + "_count36"] = np.maximum(
                0, (counts[:, -1] + 1) * np.exp2(change) - 1
            )
        result.append(output)
    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observations", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    measured = pd.read_csv(
        args.observations, dtype={k: str for k in KEYS}, keep_default_na=False
    )
    forecast = predict(measured)
    with args.output.open("x") as stream:
        forecast.to_csv(stream, index=False)
