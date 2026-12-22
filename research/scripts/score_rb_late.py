"""Read the three non-targeting controls on the two-part axis of Worster Figure 3D."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def percent_at_pixel(y, segment):
    if segment == "lower":
        return (596.75 - y) * 20 / (596.75 - 534.)
    if segment == "upper":
        return 65. + (502.5 - y) * 10 / (502.5 - 471.25)
    raise ValueError("Choose a plotted axis segment")


def score(image_path, frozen):
    from PIL import Image
    fig_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    fit_sha = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if (fig_sha != "5634f5460922dd653a0a8248b4ed9e8f50f44acfed7a66b3ac9a1586ff4f36c5"
            or fit_sha != "cf233794b4e378ad742990fa847b11e4236c3d72063b6ecf06435096f56e45dd"):
        raise ValueError("Unexpected forecast or Figure 3")
    gray = np.asarray(Image.open(image_path).convert("L"))
    series, tops = [], []
    for x, estimate, segment in [(423, 588, "lower"), (514, 572, "lower"), (603, 501, "upper")]:
        band = gray[estimate - 2:estimate + 3, [x - 7, x - 5, x + 5, x + 7]].mean(axis=1)
        y = int(estimate - 2 + np.argmin(band))
        tops.append([x, y, segment])
        series.append(percent_at_pixel(y, segment))
    fit = json.loads(frozen.read_text())
    return {"arms": fit["arms"], "observed_percent": series, "bar_tops": tops, "figure_sha256": fig_sha,
            "forecast_sha256": fit_sha, "mae_pp": {k: float(np.mean(abs(np.array(v) - series)))
                                                 for k, v in fit["predicted_percent"].items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("figure", "forecast", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(score(args.figure, args.forecast), indent=2) + "\n")
