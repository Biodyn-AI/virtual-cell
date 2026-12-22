"""Calibrate a colony-position observer from the 48-hour 0.1-ng/mL EGF BrdU bars in Kim Figure 1A."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FIGURE_SHA = "2f063016e2b21036536c0cdf312964f736e0f5fe07804dfb5ac04b878be395bc"
TRAIN = {"periphery": (1210,1227), "interior": (1232,1249)}


def figure(path):
    from PIL import Image

    if sha256(path.read_bytes()).hexdigest() != FIGURE_SHA:
        raise ValueError("Expected original embedded Kim et al. Figure 1 raster")
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def bar_percent(raster, x_interval, search_rows, axis, *, threshold=190):
    """Locate the first full-width dark bar edge, ignoring the narrow SEM whisker."""
    left,right = x_interval
    top,bottom = search_rows
    zero,upper,high = axis
    if not (0 <= left < right <= raster.shape[1] and 0 <= top < bottom <= raster.shape[0] and upper < zero):
        raise ValueError("Invalid plot limits")
    coverage = np.mean(raster[top:bottom, left:right] < threshold, axis=1)
    candidates = np.flatnonzero(coverage >= .8)
    if not len(candidates):
        raise ValueError("No continuous bar edge")
    return float(high * (zero - (top+candidates[0])) / (zero-upper))


def contact_predictions(contrast):
    return {arm: {"no_spatial_gap": 0., "unchanged_gap": contrast, "contact_gate": 0. if arm == "block" else contrast}
            for arm in ("untreated", "IgG", "block")}


def calibrate(path, plan):
    pixels = figure(path)
    axis = (250, 62, 40)
    # Each ten-percent major tick is 47 pixels above the preceding tick.
    if max(pixels[[250,203,156,109,62],1118]) >= 190:
        raise ValueError("The calibrated 0–40 percent axis changed")
    means = {position: bar_percent(pixels, band, (160,250), axis) for position,band in TRAIN.items()}
    return {"source_figure_sha256": FIGURE_SHA, "plan_sha256": sha256(plan.read_bytes()).hexdigest(),
            "donor_BrdU_percent": means, "axis": axis, "x_bands": TRAIN,
            "predicted_gap_percentage_points": contact_predictions(means["periphery"] - means["interior"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.figure, args.plan), indent=2, sort_keys=True))
