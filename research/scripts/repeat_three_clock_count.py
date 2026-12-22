"""Count H2B-positive LMU nuclei with two independent image rules calibrated on early clocks."""

import argparse
import hashlib
import itertools
import json
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def grid():
    # Order resolves exact calibration ties in favor of simple connected components.
    return [
        {"method": method, "amplitude": a, "minimum_area": area, "peak_distance": gap}
        for method in ("component", "peaks")
        for a, area in itertools.product((2.5, 1.25, 4.0), (20, 12, 32))
        for gap in ((0,) if method == "component" else (7, 10))
    ]


def detect(raw, settings):
    image = np.maximum(raw.astype(np.float32) - np.median(raw), 0)
    signal = ndi.gaussian_filter(image, 1.25)
    foreground = signal > settings["amplitude"]
    # Requiring unsmoothed support rejects isolated hot pixels regardless of their intensity.
    labels, _ = ndi.label(foreground, np.ones((3, 3), bool))
    areas = np.bincount(labels.ravel(), weights=(image > settings["amplitude"]).ravel())
    allowed = (areas >= settings["minimum_area"]) & (areas <= 2200)
    allowed[0] = False
    if not allowed.any():
        return np.empty((0, 2))
    if settings["method"] == "component":
        ids = np.flatnonzero(allowed)
        return np.asarray(ndi.center_of_mass(signal, labels, ids))
    smoothed = ndi.gaussian_filter(image, 2.3)
    gap = settings["peak_distance"]
    local = ndi.maximum_filter(smoothed, size=2 * gap + 1, mode="nearest")
    mask = allowed[labels] & (smoothed == local) & (smoothed > settings["amplitude"])
    maxima, n = ndi.label(mask)
    return (
        np.asarray(ndi.center_of_mass(smoothed, maxima, np.arange(1, n + 1)))
        if n
        else np.empty((0, 2))
    )


def plane(folder, date, field, hour):
    base = folder / "fields" / (date + "_" + field)
    source = json.loads((base / "early_source.json").read_text())
    frame = next(row for row in source["clocks"] if row["hour"] == hour)
    raw = zlib.decompress((base / f"hour_{hour:02d}.zlib").read_bytes())
    if not frame["covered"] or hashlib.sha256(raw).hexdigest() != frame["sha256"]:
        raise ValueError("Invalid source image")
    return np.frombuffer(raw, dtype=np.uint8).reshape((frame["height"], frame["width"]))


def evaluate(folder, settings, refs):
    output = []
    for r in refs:
        mask = plane(folder, r["date"], r["field"], r["hour"])
        n = len(detect(mask, settings))
        output.append(
            {
                "date": r["date"],
                "field": r["field"],
                "hour": r["hour"],
                "observed": r["reviewed_count"],
                "estimated": n,
            }
        )
    return output


def choose(folder):
    sub = folder / "calibration"
    ref = json.loads((sub / "calibration_reference.json").read_text())
    fitted = []
    for params in grid():
        rows = evaluate(folder, params, ref)
        fitted.append(
            {
                "settings": params,
                "error": sum(abs(r["estimated"] - r["observed"]) for r in rows),
                "images": rows,
            }
        )
    selected = min(fitted, key=lambda x: x["error"])
    other = min(
        (
            r
            for r in fitted
            if r["settings"]["method"] != selected["settings"]["method"]
        ),
        key=lambda x: x["error"],
    )
    (sub / "frozen_choice.json").write_text(
        json.dumps(
            {"selected": selected, "alternative": other, "grid": fitted}, indent=2
        )
        + "\n"
    )


def check(folder):
    sub = folder / "calibration"
    choice = json.loads((sub / "frozen_choice.json").read_text())
    refs = json.loads((sub / "check_reference.json").read_text())
    out = {}
    for rule in ("selected", "alternative"):
        rows = evaluate(folder, choice[rule]["settings"], refs)
        observed = np.array([r["observed"] for r in rows])
        estimate = np.array([r["estimated"] for r in rows])
        errors = estimate - observed
        out[rule] = {
            "images": rows,
            "mae": float(abs(errors).mean()),
            "bias_fraction": float(errors.sum() / observed.sum()),
            "within_two": int((abs(errors) <= 2).sum()),
            "accepted": bool(
                abs(errors).mean() <= max(1.0, 0.1 * observed.mean())
                and abs(errors.sum()) <= 0.1 * observed.sum()
                and (abs(errors) <= 2).sum() >= 5
            ),
        }
    (sub / "measurement_acceptance.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("action", choices=("choose", "check"))
    args = cli.parse_args()
    {"choose": choose, "check": check}[args.action](args.folder)
