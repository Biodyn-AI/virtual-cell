"""Measure exact two-clone ambiguity and retain native optimization status per dose."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_sparse_growth_phenopop import groups, KEY, names_for


def equivalent_range(dose, first, params):
    p = float(params[0])
    one, two = np.reshape(params[1:9], (2, 4))
    # The observed 24-hour dose curve identifies these products, leaving p free within the original alpha bounds.
    a, b = p * np.exp(24 * one[0]), (1 - p) * np.exp(24 * two[0])
    maximal_rate_factor = np.exp(0.1 * 24)
    lower = max(0.0, a / maximal_rate_factor, 1 - b)
    upper = min(0.5, a, 1 - b / maximal_rate_factor)
    if lower > upper + 1e-10:
        raise ValueError("Fitted native parameters lie outside their published bounds")
    lower, upper = min(lower, p), max(upper, p)

    def shape(par):
        _, bottom, half, slope = par
        return (bottom + (1 - bottom) / (1 + (dose / half) ** slope)) ** 24

    u, v = a * shape(one), b * shape(two)

    def forward(fraction):
        s = np.divide(
            u * u, fraction, out=np.zeros_like(u), where=np.asarray(fraction) > 0
        )
        return first * (s + v * v / (1 - fraction))

    optimum = np.clip(
        np.divide(u, u + v, out=np.zeros_like(u), where=u + v > 0), lower, upper
    )
    return np.column_stack(
        [forward(optimum), np.maximum(forward(lower), forward(upper))]
    )


def diagnose(root, starts):
    stage = root / "phenopop" if starts == 8 else root / "phenopop" / f"native{starts}"
    observed = pd.read_csv(
        root / "receiving.csv.gz", usecols=[*KEY, "count24", "count48"]
    )
    records = {}
    for p in stage.glob("shard_*.jsonl"):
        for ln in p.read_text().splitlines():
            record = json.loads(ln)
            key = tuple(record["group"])
            if key in records:
                raise ValueError("Repeated optimizer receipt")
            records[key] = record
    names = names_for(starts)[:3]
    flags = np.full((len(observed), 3), True)
    rebuilt = [[] for _ in range(len(observed))]
    details = []
    for key, curve in groups(observed):
        reported = records[tuple(key)]["native"]
        chosen = reported.get("bic_selected_components")
        fit = [
            reported.get(str(i), {}).get("selected_converged", False) for i in (1, 2)
        ]
        flags[curve.index] &= np.array([*fit, fit[chosen - 1] if chosen else False])
        r = {"group": key, "converged": fit, "bic_chosen": chosen}
        # Independently integrate the published hourly rate in base-e space over 48 elapsed hours.
        native_predictions = []
        for n in (1, 2):
            estimate = reported.get(str(n), {})
            if estimate.get("objective") is None:
                native_predictions.append(np.full(len(curve), np.nan))
                continue
            params = estimate["parameters"]
            proportions = [1] if n == 1 else [params[0], 1 - params[0]]
            counts = np.zeros(len(curve))
            for weight, (alpha, floor, ec, slope) in zip(
                proportions, np.reshape(params[n - 1 : -2], (n, 4))
            ):
                sensitivity = floor + (1 - floor) / (
                    1 + (curve.dose.to_numpy() / ec) ** slope
                )
                counts += (
                    weight
                    * np.exp(48 * alpha)
                    * sensitivity**48
                    * curve.count24.to_numpy()
                )
            native_predictions.append(
                np.log2((counts + 1) / (curve.count48.to_numpy() + 1))
            )
        native_predictions.append(
            native_predictions[chosen - 1] if chosen else np.full(len(curve), np.nan)
        )
        for index, row in zip(curve.index, np.stack(native_predictions).T):
            rebuilt[index].append(row)
        if "2" in reported:
            params = reported["2"]["parameters"]
            bounds = equivalent_range(
                curve.dose.to_numpy(), curve.count24.to_numpy(), params
            )
            width = np.log2((bounds[:, 1] + 1) / (bounds[:, 0] + 1))
            positive = curve.dose.to_numpy() > 0
            r["max_equivalent_positive_count_log2_width"] = float(width[positive].max())
            r["mean_positive_count_log2_width"] = float(width[positive].mean())
        details.append(r)
    table = observed[KEY].copy()
    table[names] = flags
    table.to_csv(
        stage / "convergence_mask.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    out = {}
    for site, block in observed.groupby("site"):
        use = block.index[block.dose > 0]
        curves = [
            d["max_equivalent_positive_count_log2_width"]
            for d in details
            if d["group"][0] == site and "max_equivalent_positive_count_log2_width" in d
        ]
        out[site] = {
            "positive_doses": len(use),
            "selected_converged_positive_rows": dict(
                zip(names, flags[use].sum(0).tolist())
            ),
            "curves": len(curves),
            "curves_with_at_least_one_count_ratio_above_1_10": int(
                np.sum(np.array(curves) > np.log2(1.1))
            ),
            "largest_same_early_curve_future_log2_width": max(curves, default=None),
        }
    (stage / "structural_diagnostics.json").write_text(
        json.dumps({"sites": out, "curves": details}, indent=2, allow_nan=False) + "\n"
    )
    filename = (
        "phenopop_forecasts.csv.gz"
        if starts == 8
        else f"phenopop_native{starts}_forecasts.csv.gz"
    )
    issued = pd.read_csv(root / filename)
    pd.testing.assert_frame_equal(issued[KEY], observed[KEY])
    expected = np.stack([np.nanmedian(row, axis=0) for row in rebuilt])
    actual = issued[names].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8, equal_nan=True)
    (stage / "equation_replay.json").write_text(
        json.dumps(
            {
                "rows": len(issued),
                "native_outputs": names,
                "finite_cells": int(np.isfinite(actual).sum()),
                "largest_absolute_log2_error": float(np.nanmax(abs(actual - expected))),
            },
            indent=2,
        )
        + "\n"
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--starts", choices=[8, 32, 200], type=int, default=8)
    a = cli.parse_args()
    print(diagnose(a.root, a.starts))
