"""Measure the four labelled MCF10A pRb density curves in Miller Figure 1A."""
import argparse
import gzip
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from rb_external_miller import summarize
from rb_external_min import sha

PDF_SHA = "10c2a6b2d5d87232e8f3a26d14571886d61ec9f6ae25b71a144a6ec70daa52d2"
LOCK_SHA = "69e3f7af9f7f5687893b5d15a7b25aac1709186e588691311e4fede0e2687ae9"
COLORS = (
    "rgb(0%, 54.510498%, 78.823853%)",
    "rgb(100%, 37.646484%, 11.372375%)",
    "rgb(100%, 72.549438%, 0%)",
    "rgb(65.490723%, 26.274109%, 63.137817%)",
)


def paths(svg):
    polylines = {}
    with gzip.open(svg) as handle:
        for _, element in ET.iterparse(handle):
            color = element.get("stroke")
            transform = element.get("transform", "")
            if color not in COLORS or not transform.startswith("matrix("):
                continue
            a, b, c, d, tx, ty = map(float, transform[7:-1].split(","))
            # Fig. 1A, MCF10A pRb. Adjacent RPE and Ki67 use different axes.
            if not (215 < tx < 219 and abs(ty - 163.933283) < .001):
                continue
            if not (a > 0 and b == c == 0 and d == -a):
                raise ValueError("Unexpected page coordinates")
            vertices = re.findall(r"[ML]\s+([-\d.eE+]+)\s+([-\d.eE+]+)", element.get("d", ""))
            xy = np.asarray(vertices, dtype=float)
            x, y = tx + a * xy[:, 0], -d * xy[:, 1]
            if color in polylines or len(x) < 80 or np.any(np.diff(x) <= 0):
                raise ValueError("Expected one ordered density polyline per time")
            polylines[color] = (x, np.maximum(y, 0))
    if set(polylines) != set(COLORS):
        raise ValueError("Missing labelled density curve")
    return [polylines[color] for color in COLORS]


def fraction_above(x, density, threshold):
    # Insert the crossing to avoid rounding the threshold to a grid point.
    above = x > threshold
    upper_x = np.r_[threshold, x[above]]
    upper_y = np.r_[np.interp(threshold, x, density), density[above]]
    return float(100 * trapezoid(upper_y, upper_x) / trapezoid(density, x))


def control_thresholds(x, density):
    probability = density / sum(density)
    weight = np.cumsum(probability)
    moment = np.cumsum(probability * x)
    valid = (weight > 1.e-8) & (weight < 1 - 1.e-8)
    variance = np.full(len(x), -np.inf)
    variance[valid] = (moment[-1] * weight[valid] - moment[valid]) ** 2 / (weight[valid] * (1 - weight[valid]))
    # Find the two strongest local peaks of the untreated bimodal curve.
    peaks, _ = find_peaks(density, prominence=.01 * max(density))
    if len(peaks) < 2:
        raise ValueError("No two untreated peaks available for midpoint sensitivity")
    stronger = peaks[np.argsort(density[peaks])[-2:]]
    return {"otsu": float(x[np.argmax(variance)]),
            "midpoint": float(np.mean(x[stronger]))}


def score(raw, frozen):
    if sha(raw / "Miller2018.pdf") != PDF_SHA or sha(frozen) != LOCK_SHA:
        raise ValueError("Original PDF or forecast differs from frozen record")
    svg = raw / "Miller_fig1.svg.gz"
    lines = paths(svg)
    x = np.arange(210., 275., .005)
    densities = [np.interp(x, px, py, left=0, right=0) for px, py in lines]
    forecasts = json.loads(frozen.read_text())["forecast_percent"]
    thresholds = control_thresholds(x, densities[0])
    panels = {}
    for name, t in thresholds.items():
        actual = np.array([fraction_above(x, y, t) for y in densities])
        panels[name] = {
            "threshold_pdf_pt": t, "observed_percent": actual.tolist(),
            "threshold_minus_plus_half_pt": [[fraction_above(x, y, t + delta) for y in densities] for delta in (-.5,.5)],
            "scores": {k:summarize(actual, v) for k, v in forecasts.items()},
        }
    return {"source": "Miller et al., Cell Reports 2018, Fig 1A MCF10A pRb S807/811",
            "pdf_sha256": PDF_SHA, "svg_gzip_sha256": sha(svg), "frozen_sha256": LOCK_SHA,
            "times_hours": [0,24,48,72], "vertices": [len(px) for px, _ in lines],
            "pdf_density_areas": [float(trapezoid(y,x)) for y in densities], "panels": panels}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(score(args.raw, args.frozen), indent=2, allow_nan=False) + "\n")
