"""Recover the plotted mean markers from Albeck et al. Figure 1J, in source pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_panel(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "d99909aefcf0673c7292f83c90558ac0a4b373beca909d2997f25efd6ec578b2":
        raise ValueError("Expected the 681 by 1050 NIH manuscript Figure 1 JPEG")
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=int)
    # The first point is labeled zero to the left of the axis break.
    doses = [0, 2, 5, 10, 20, 50, 100, 200, 500, 2000, 20000]
    centers = [413, 458, 475, 489, 502, 520, 534, 547, 565, 592, 637]
    if not np.allclose(444 + 45 * np.log10(doses[1:]), centers[1:], atol=1.1):
        raise ValueError("Marker locations differ from the logarithmic axis ticks")
    ys, percentages = {}, {}
    for threshold in (50, 70, 90):
        positions = []
        for x in centers:
            red, green, blue = rgb[809:1024, x - 1:x + 2].transpose(2, 0, 1)
            # Center of the red dot at the black error bar, using a three-pixel strip.
            rows = np.where((red > 140) & (red - green > threshold) & (red - blue > 50))[0]
            if not len(rows):
                raise ValueError("Missing pRb marker")
            positions.append(float(809 + np.median(rows)))
        ys[threshold] = positions
        percentages[threshold] = ((1024.5 - np.array(positions)) * 90 / (1024.5 - 808)).tolist()
    return {"figure_sha256": digest, "doses_pg_ml": doses, "percent_pRb_positive": percentages[70],
            "marker_x_px": centers, "marker_y_px": ys[70], "percent_at_red_threshold": percentages,
            "y_ticks_px": {"zero_percent": 1024.5, "ninety_percent": 808},
            "reported_error_bars": "standard deviation of six replicates"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(read_panel(args.image), indent=2) + "\n")
