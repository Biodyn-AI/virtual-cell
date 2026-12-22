"""Describe four-laboratory tradeoffs among the already scored 72-hour forecasting methods."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(scores):
    names = sorted(set.intersection(*(set(bank) for bank in scores.values())))
    best = {site: min(bank.values()) for site, bank in scores.items()}
    if not names or min(best.values()) <= 0:
        raise ValueError("Positive common loss denominator and shared methods required")
    ranked = []
    for name in names:
        ratios = {site: bank[name] / best[site] for site, bank in scores.items()}
        ranked.append(
            {
                "method": name,
                "worst_ratio": max(ratios.values()),
                "mean_ratio": float(np.mean(list(ratios.values()))),
                "ratios": ratios,
                "ranks": {
                    site: 1 + sum(e < bank[name] - 1e-12 for e in bank.values())
                    for site, bank in scores.items()
                },
            }
        )
    ranked.sort(key=lambda r: (r["worst_ratio"], r["mean_ratio"], r["method"]))
    return {
        "shared_methods": len(names),
        "site_fields": {site: len(bank) for site, bank in scores.items()},
        "lowest_observed_error": best,
        "observed_first_at_every_site": [
            r["method"] for r in ranked if all(x == 1 for x in r["ranks"].values())
        ],
        "ranked": ranked,
        "interpretation": "Descriptive selection on measured outcomes, without an independent confirmation for its winner.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("treated_stage", type=Path)
    cli.add_argument("untreated_stage", type=Path)
    cli.add_argument("output", type=Path)
    c = cli.parse_args()
    # Both files are post-release scientific scores from the complete local competitor field.
    t = json.loads((c.treated_stage / "development_extension/scores.json").read_text())
    u = json.loads((c.untreated_stage / "scores.json").read_text())
    measured = {s: dict(x["ranking_log2"]) for s, x in t["sites"].items()}
    measured.update(
        {
            s: {r["name"]: r["mae"] for r in x["log_change"]["ranking"]}
            for s, x in u["sites"].items()
        }
    )
    if len(measured) != 4:
        raise ValueError("All four registered sites must be available")
    result = summarize(measured)
    result["treated_forecast_seal"] = t["joint_seal_sha256"]
    result["untreated_forecast_seal"] = u["source"]["joint_sha256"]
    c.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
