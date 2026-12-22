"""Estimate repeatability from independent physical wells using the frozen 48-hour forecast."""

import argparse
import json
from pathlib import Path
import numpy as np


def repeat_gain(actual, forecast, weights):
    """Rowwise multiplicities define whole-well resamples, with the target excluded from its own reference."""
    count = weights.sum(1)
    balance = np.zeros(len(weights))
    for j in range(len(actual)):
        others = np.delete(np.arange(len(actual)), j)
        order = others[np.argsort(actual[others])]
        supply = weights[:, order].cumsum(1)
        n = count - weights[:, j]
        a = (supply > ((n - 1) // 2)[:, None]).argmax(1)
        b = (supply > (n // 2)[:, None]).argmax(1)
        median = (actual[order[a]] + actual[order[b]]) / 2
        balance += weights[:, j] * (
            np.abs(median - actual[j]) - abs(forecast[j] - actual[j])
        )
    return balance / count


def evaluate(root):
    if not (root / "joint_release.json").is_file():
        raise ValueError("Joint holdout is not open")
    rng = np.random.default_rng(20261207)
    draws = 5000
    out = {}
    with np.load(root / "truth_48.npz") as y, np.load(root / "forecasts_48.npz") as f:
        nominee = json.loads((root / "development/choice.json").read_text())["selected"]
        values = f["values"][f["names"].tolist().index(nominee)]
        actual = y["actual"]
        site_z = f["site"]
        density = f["line"]
        dose = f["dose"]
        well = f["well"]
        for site in sorted(set(site_z)):
            if not site.startswith("Boston"):
                continue
            groups = []
            expt = []
            for condition in sorted(set(density[site_z == site])):
                d = []
                available = (
                    (site_z == site)
                    & (density == condition)
                    & (dose > 0)
                    & np.isfinite(actual)
                )
                for x in sorted(set(dose[available])):
                    rows = np.flatnonzero(available & (dose == x))
                    n = len(rows)
                    if n < 2 or len(set(well[rows])) != n:
                        continue
                    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
                    # A bootstrap with only one distinct well cannot define a physical independent reference.
                    bad = weights.max(1) == n
                    while bad.any():
                        weights[bad] = rng.multinomial(
                            n, np.full(n, 1 / n), size=int(bad.sum())
                        )
                        bad = weights.max(1) == n
                    yy = actual[rows]
                    pp = values[rows]
                    observed = repeat_gain(yy, pp, np.ones((1, n), dtype=int))[0]
                    intervals = repeat_gain(yy, pp, weights)
                    d.append(np.r_[observed, intervals])
                    groups.append(n)
                if d:
                    expt.append(np.mean(d, axis=0))
            if expt:
                g = np.mean(expt, axis=0)
                out[site] = {
                    "physical_wells": int(sum(groups)),
                    "strata": len(groups),
                    "wet_labs": 1,
                    "min_max_replicates": [min(groups), max(groups)],
                    "other_well_median_mae_minus_model_mae": float(g[0]),
                    "paired_CI95": np.quantile(g[1:], [0.025, 0.975]).tolist(),
                }
    (root / "physical_repeat_reference.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
