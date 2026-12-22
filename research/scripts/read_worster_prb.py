"""Measure bar tops from the authors' original Worster et al. Figure 1A."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_panel(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "4b465b1d05b53bc74bb0869d773d4c82b0ee0c9b8a09bde5dae1a5949b211ae5":
        raise ValueError("Expected the 800 by 574 NIH manuscript figure")
    gray = np.array(Image.open(path).convert("L"), dtype=float)
    # Four bars per series; use the broad horizontal top edge away from the
    # central error-bar stem. Record source coordinates to permit independent review.
    coordinates = {"none": [(80, 210), (154, 173), (236, 81), (318, 68)],
                   "IGF1": [(96, 214), (170, 125), (253, 53), (335, 48)],
                   "insulin": [(111, 217), (186, 146), (269, 54), (352, 47)]}
    positions, percents = {}, {}
    for arm, bars in coordinates.items():
        ys = []
        for x, y in bars:
            columns = [x - 5, x - 4, x + 4, x + 5]
            band = gray[y - 2:y + 3, columns].mean(axis=1)
            ys.append(int(y - 2 + np.argmin(band)))
        positions[arm] = ys
        percents[arm] = ((220.25 - np.array(ys)) * 80 / (220.25 - 49.5)).tolist()
    return {"figure_sha256": digest, "doses_pg_ml": [0, 500, 2000, 20000], "percent_pRb_positive": percents,
            "bar_centers_x_px": {k: [x for x, _ in v] for k, v in coordinates.items()}, "bar_tops_y_px": positions,
            "y_ticks_px": {"zero_percent": 220.25, "eighty_percent": 49.5},
            "error_bars": "triplicate SD from one representative experiment"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(read_panel(args.image), indent=2) + "\n")
