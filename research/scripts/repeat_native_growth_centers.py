"""Reconcile native TIFF identities with the original TrackMate spot centers at disputed early clocks."""

import argparse
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage


def compare_centers(mask, positions, pixels_per_unit):
    spot_ids = [str(point[0]) for point in positions]
    if len(set(spot_ids)) != len(spot_ids):
        raise ValueError("Duplicated original spot ID")
    xy = np.array([point[1:] for point in positions], dtype=float)
    x, y = np.rint(xy * pixels_per_unit).astype(int).T
    if np.any((x < 0) | (x >= mask.shape[1]) | (y < 0) | (y >= mask.shape[0])):
        raise ValueError("Original spot center lies outside its native image")
    background = mask == 0
    outside = background[y, x]
    if outside.any():
        nearest = ndimage.distance_transform_edt(
            background, return_distances=False, return_indices=True
        )
        y[outside], x[outside] = nearest[:, y[outside], x[outside]]
    assigned = mask[y, x]
    labels, multiplicity = np.unique(assigned, return_counts=True)
    repeated = []
    for lab in labels[multiplicity > 1]:
        grouped, count = ndimage.label(mask == lab, np.ones((3, 3)))
        match = np.flatnonzero(assigned == lab)
        repeated.append(
            {
                "label": int(lab),
                "spot_ids": [spot_ids[i] for i in match],
                "connected_regions": count,
                "center_components": grouped[y[match], x[match]].tolist(),
            }
        )
    return {
        "spots": len(spot_ids),
        "labels": len(np.unique(mask[~background])),
        "unmatched_labels": sorted(set(np.unique(mask[~background]).tolist()) - set(labels.tolist())),
        "centers_on_background": int(outside.sum()),
        "repeated_labels": repeated,
    }


def review(folder):
    header = (folder / "header.bin").read_bytes()
    offset = struct.unpack_from(">I", header, 4)[0]
    entries = struct.unpack_from(">H", header, offset)[0]
    scales = {}
    for entry in range(entries):
        tag, kind, n, pointer = struct.unpack_from(">HHII", header, offset + 2 + 12 * entry)
        if tag in (282, 283) and kind == 5 and n == 1:
            numerator, denominator = struct.unpack_from(">II", header, pointer)
            scales[tag] = numerator / denominator
    if 282 not in scales or scales[282] != scales.get(283):
        raise ValueError("Expected matched X and Y physical resolutions")
    source = json.loads((folder / "early_sources.json").read_text())
    points = [json.loads(row) for row in (folder / "early_discrepancy_centers.jsonl").read_text().splitlines()]
    if {r["hour"] for r in points} != {13, 19}:
        raise ValueError("Expected only the two registered discrepant early frames")
    out = {"pixels_per_micrometre": scales[282], "hours": {}}
    with zipfile.ZipFile(folder / "early_native_ranges.zip") as native:
        for record in points:
            hour = record["hour"]
            with zipfile.ZipFile(io.BytesIO(native.read(f"{hour:02}_native_uint16.zip"))) as plane:
                raw = plane.read("source.bin")
            mask = np.frombuffer(raw, dtype=">u2").reshape(
                source["layout"]["height"], source["layout"]["width"]
            )
            out["hours"][hour] = compare_centers(mask, record["spots"], scales[282])
    (folder / "early_discrepancy_review.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    review(cli.parse_args().folder)
