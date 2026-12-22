"""Reproduce the two external glutamine pulse forecasts from the published color bars."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

from superiority_carbon_slowdown import relaxation
from superiority_carbon_kinetics import extrapolators

CENTERS = {"HEK293": [160, 266, 374, 481], "HCT116": [736, 844, 951, 1058]}
PALETTE = np.array(
    [[255, 255, 255], [68, 84, 161], [205, 36, 41], [15, 14, 12]], dtype=float
)


def bars(image, centers, offset):
    readings = []
    for center in centers:
        pixels = image[56:379, center + offset].astype(float).copy()
        # The top and bottom outline is drawn through the boundary. Continue
        # the adjacent interior color to its center, on both ends of each bar.
        pixels[:3] = pixels[3]
        pixels[-4:] = pixels[-5]
        color = ((pixels[:, None] - PALETTE[None]) ** 2).sum(axis=2).argmin(axis=1)
        if np.any(np.diff(color) < 0):
            raise ValueError(f"Unexpected figure segment order at {center}")
        readings.append(np.bincount(color, minlength=4) / len(color))
    return np.array(readings)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def main(stage, folder):
    initial = folder / "pulse_inputs.json"
    frozen = folder / "pulse_forecasts.json"
    seal = folder / "pulse_seal.json"
    if stage == "freeze":
        panels = json.loads(initial.read_text())
        preds = {}
        for offset, cells in panels.items():
            preds[offset] = {}
            for cell, readings in cells.items():
                y = np.array(readings)
                times = np.array([15.0, 30.0, 60.0])
                pred = extrapolators(times, y, 180.0)
                pred["relaxation"] = relaxation(times, y, 180.0)
                preds[offset][cell] = {k: v.tolist() for k, v in pred.items()}
        dump(frozen, preds)
        dump(seal, {p.name: checksum(p) for p in (initial, frozen)})
        return
    with Image.open(folder / "source/glutamine-000.jpg") as raw:
        image = np.array(raw.convert("RGB"))
    if image.shape != (419, 1302, 3):
        raise ValueError("Unexpected source resolution")
    if stage == "prepare":
        dump(
            initial,
            {
                str(d): {k: bars(image, v[:3], d).tolist() for k, v in CENTERS.items()}
                for d in (-4, 0, 4)
            },
        )
        return
    for name, value in json.loads(seal.read_text()).items():
        if checksum(folder / name) != value:
            raise ValueError(f"Changed sealed file {name}")
    scores = {}
    for d, cells in json.loads(frozen.read_text()).items():
        scores[d] = {}
        for cell, bank in cells.items():
            actual = bars(image, CENTERS[cell][-1:], int(d))[0]
            loss = {
                k: float(np.abs(np.asarray(v) - actual).sum() / 2)
                for k, v in bank.items()
            }
            scores[d][cell] = {"observed": actual.tolist(), "tv": loss}
    dump(folder / "pulse_scores.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "freeze", "score"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    main(args.stage, args.folder)
