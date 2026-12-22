"""Research calculator for normalized single-agent curves in percentage points."""

import json
import sys
from pathlib import Path

import numpy as np

from scripts import growth1129 as base

ISSUED = "691de243c4a742f4d4dcabd2b5502f409ad44f480d669926b257fc30944ca535"


def estimate(x, y, a, b):
    """Return x-by-y matrices excluding the vehicle axes. No fitting or scoring."""
    grid = base.shape.from_margins(x, y, a, b)
    if min(len(x), len(y)) < 4 or a[0] != 100:
        raise ValueError(
            "Supply the 100-point vehicle and at least three positive doses on each axis"
        )
    path = base.verified(
        Path(__file__).resolve().parents[1] / "results/growth1129_issued.json", ISSUED
    )
    weights = np.asarray(json.loads(path.read_text())["calibration"])
    inputs = base.neighborhoods(grid, True)
    correction = (
        base.signed_action(inputs) + base.calibration_features(inputs) @ weights
    )
    bliss = base.original.references(grid)["bliss"]
    return {
        name: values.reshape(len(x) - 1, len(y) - 1)
        for name, values in [
            ("correction", correction),
            ("bliss", bliss),
            ("blend", (correction + bliss) / 2),
        ]
    }


if __name__ == "__main__":
    estimates = estimate(**json.load(sys.stdin))
    print(json.dumps({k: v.tolist() for k, v in estimates.items()}, allow_nan=False))
