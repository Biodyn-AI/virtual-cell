"""Measure spatial agreement with the pre-recorded independent visual nucleus centers."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match(reviewed_xy, detected_yx, radius):
    manual = np.asarray(reviewed_xy, float).reshape((-1, 2))
    automatic = np.asarray(detected_yx, float).reshape((-1, 2))[:, ::-1]
    d = cdist(manual, automatic)
    # A rejected pair must cost more than every feasible within-radius distance combined.
    cost = np.where(d <= radius, d, (len(manual) + len(automatic) + 1) * (radius + 1))
    i, j = linear_sum_assignment(cost)
    accepted = d[i, j] <= radius
    distances = d[i[accepted], j[accepted]].tolist()
    n = len(distances)
    return {
        "true_positive": n,
        "false_negative": len(manual) - n,
        "false_positive": len(automatic) - n,
        "distances_pixels": distances,
    }


def review(folder):
    receipt = json.loads((folder / "independent_check.json").read_text())
    out = {}
    for radius in (5, 8, 12, 16):
        by_date = {}
        for r in receipt["images"]:
            pair = match(r["reviewer_centers_xy"], r["detected_points_yx"], radius)
            by_date.setdefault(r["date"], []).append(pair)
        results = {}
        for date, records in [
            *by_date.items(),
            ("all", [r for group in by_date.values() for r in group]),
        ]:
            counts = {
                k: sum(r[k] for r in records)
                for k in ("true_positive", "false_positive", "false_negative")
            }
            hit = counts["true_positive"]
            d = [x for r in records for x in r["distances_pixels"]]
            results[date] = {
                **counts,
                "precision": hit / (hit + counts["false_positive"]),
                "recall": hit / (hit + counts["false_negative"]),
                "median_center_error_pixels": float(np.median(d)),
            }
        out[str(radius)] = results
    (folder / "spatial_validation.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out["8"]["all"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    review(cli.parse_args().folder)
