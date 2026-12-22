"""Read the specified drug bars from Figure 5A in the public colorectal organoid study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SHA = "9afe2b5a86c18e86174b26e9421b2f527184a896dc7592225501ba64a53e7842"
SAMPLES = (("023-O", "030-O", "052-O"), ("086-O", "032-O", "134-O"))


def bar_top(image, center, top, bottom):
    # Use a majority of the middle of the colored bar. The narrow error bar and its
    # black cap have little or zero saturation, whereas the colored fill spans the bar.
    strip = image[top:bottom, center - 10 : center + 11].astype(int)
    saturated = (strip.max(axis=2) - strip.min(axis=2)) > 60
    rows = np.flatnonzero(np.mean(saturated, axis=1) >= 0.7)
    if len(rows) < 2 or np.any(np.diff(rows) > 2):
        raise ValueError("Could not isolate a filled drug bar")
    return top + int(rows[0]) - 1


def ticks(image, x, window):
    a, b = window
    column = image[a:b, x]
    lines = np.flatnonzero(column.max(axis=1) < 110)
    groups = np.split(lines, np.flatnonzero(np.diff(lines) != 1) + 1)
    if len(groups) != 3:
        raise ValueError("Expected 100, 50 and 0 percent ticks")
    high, middle, base = [a + np.mean(group) for group in groups]
    if abs(middle - (high + base) / 2) > 1:
        raise ValueError("Nonlinear scale")
    return base, base - high


def extract(path, part):
    if hashlib.sha256(path.read_bytes()).hexdigest() != IMAGE_SHA:
        raise ValueError("Unsupported image file")
    image = np.asarray(Image.open(path).convert("RGB"))
    records = []
    patients = []
    doses = []
    spans = []
    # Axis locations establish the six original plots. The bar positions were taken only
    # from the bottom colored strip just above zero, before any outcome heights were read.
    for row, samples in enumerate(SAMPLES):
        window = (75 + 660 * row, 565 + 660 * row)
        for column, patient in enumerate(samples):
            base, span = ticks(image, [120, 732, 1346][column], window)
            offset = [0, 613, 1226][column]
            for dose, first in [(2, 176), (6, 418)]:
                centers = [first, first + 66] if part == "single" else [first + 132]
                heights = [
                    (base - bar_top(image, offset + x, window[0], int(base) - 4)) / span
                    for x in centers
                ]
                patients.append(patient)
                doses.append(dose)
                records.append(heights if part == "single" else heights[0])
                spans.append(span)
    return {
        "figure": "5A",
        "published_image_sha256": IMAGE_SHA,
        "donors": patients,
        "dose_uM": doses,
        "monotherapy" if part == "single" else "combination": records,
        "pixels_per_unit": spans,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["single", "combination"])
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(extract(args.image, args.part), indent=2) + "\n")
