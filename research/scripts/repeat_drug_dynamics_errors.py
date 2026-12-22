"""Describe missed future rate changes after the registered held experiment is open."""

import argparse
import json
from pathlib import Path

import numpy as np


def describe(actual, nominee, rival, previous):
    change = actual - previous
    report = {"rows": len(actual)}
    for key, mask in [
        ("all", np.ones(len(actual), bool)),
        ("declining", actual < 0),
        ("growing_or_flat", actual >= 0),
        ("future_accelerated", change > 0),
        ("future_decelerated", change < 0),
    ]:
        if not mask.any():
            continue
        y = actual[mask]
        p = nominee[mask]
        q = rival[mask]
        report[key] = {
            "rows": int(mask.sum()),
            "median_true_change": float(np.median(y)),
            "median_change_from_previous_rate": float(np.median(change[mask])),
            "nominee_signed_bias": float(np.mean(p - y)),
            "rival_signed_bias": float(np.mean(q - y)),
            "nominee_unweighted_mae": float(np.mean(np.abs(p - y))),
            "rival_unweighted_mae": float(np.mean(np.abs(q - y))),
            "nominee_direction_accuracy": float(np.mean((p < 0) == (y < 0))),
            "rival_direction_accuracy": float(np.mean((q < 0) == (y < 0))),
        }
    return report


def review(root):
    scored = json.loads((root / "expanded_scores_58.json").read_text())
    with (
        np.load(root / "forecasts_48_expanded.npz") as predictions,
        np.load(root / "truth_48.npz") as targets,
        np.load(root / "prefix_48.npz") as history,
    ):
        names = predictions["names"].tolist()
        y = targets["actual"]
        p = predictions["values"]
        x = history["prefix"]
        output = {}
        for site, score in scored["results"]["48"].items():
            keep = (targets["site"] == site) & (targets["dose"] > 0) & np.isfinite(y)
            report = describe(
                y[keep],
                p[names.index(scored["nominee"]), keep],
                p[names.index(score["best_competitor"]), keep],
                x[keep, -1] - x[keep, 4],
            )
            output[site] = {"best_competitor": score["best_competitor"], **report}
    (root / "retrospective_errors.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    review(parser.parse_args().root)
