"""Issue exact bounded-growth forecasts and choose controls using other early acquisition dates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth_fit import save_parts
from repeat_native_growth_history import CLOCKS


def interval_models(raw):
    raw = np.asarray(raw, float)
    if (
        raw.ndim != 2
        or raw.shape[1] < 2
        or not np.isfinite(raw).all()
        or (raw < 0).any()
    ):
        raise ValueError("At least two nonnegative observed clocks are required")
    shifted = raw + 1
    prev, now = shifted[:, -2], shifted[:, -1]
    out = {
        "hold": now - 1,
        "log_recent": np.maximum(0, now**2 / prev - 1),
        "count_recent": np.maximum(0, 2 * now - prev - 1),
        "damped_log": np.maximum(0, now * (now / prev) ** 0.75 - 1),
    }
    for factor in (1.25, 2, 4):
        capacity = factor * shifted.max(axis=1)
        odds = now / (capacity - now)
        next_odds = odds**2 / (prev / (capacity - prev))
        out[f"exact_logistic_{factor:g}"] = np.maximum(
            0, capacity * next_odds / (1 + next_odds) - 1
        )
        old_gap = np.log(capacity / prev)
        gap = np.log(capacity / now)
        out[f"exact_gompertz_{factor:g}"] = np.maximum(
            0, capacity * np.exp(-(gap**2) / old_gap) - 1
        )
    return out


def issue(raw, dates):
    dates = np.asarray(dates)
    early = interval_models(raw[:, :2])
    later = interval_models(raw)
    observed = np.log2(raw[:, 2] + 1)
    log2 = {k: np.log2(v + 1) - observed for k, v in later.items()}
    keys = list(early)
    loss = np.array([np.abs(np.log2(early[k] + 1) - observed) for k in keys])
    pred = np.empty(len(dates))
    for day in np.unique(dates):
        calibration = [d for d in np.unique(dates) if d != day] or [day]
        means = np.array([loss[:, dates == d].mean(axis=1) for d in calibration]).mean(
            axis=0
        )
        chosen = keys[int(np.argmin(means))]
        pred[dates == day] = log2[chosen][dates == day]
    # The simple hold/log/count continuations already exist under their canonical identifiers.
    return {
        "bounded/" + k: v
        for k, v in log2.items()
        if k not in ("hold", "log_recent", "count_recent")
    } | {"bounded/other_dates_early_selection": pred}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("panel")
    p = cli.parse_args()
    frame = pd.read_csv(p.stage / "receiving" / (p.panel + ".csv"), dtype={"date": str})
    out = issue(frame[CLOCKS].to_numpy(), frame.date)
    save_parts(p.stage / "parts" / (p.panel + "_bounded.npz"), frame.group_id, out)
