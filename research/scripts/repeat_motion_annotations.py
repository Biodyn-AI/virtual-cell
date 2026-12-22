"""Measure uncertainty in the operational position label in Rotterdam tracking data."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import center_of_mass
import tifffile
from repeat_motion_score import assess, collect, verify_release


def match_markers(markers, outlines, scale):
    matches = {}
    for m in np.unique(markers[markers > 0]):
        inside = outlines[markers == m]
        positive = inside[inside > 0]
        if len(positive):
            ids, counts = np.unique(positive, return_counts=True)
            j = int(counts.argmax())
            if counts[j] > len(inside) / 2:
                matches[m] = ids[j]
    freq = Counter(matches.values())
    unique = {m: v for m, v in matches.items() if freq[v] == 1}
    if not unique:
        return {}
    coords = center_of_mass(
        np.ones_like(outlines, dtype=np.uint8), outlines, list(unique.values())
    )
    return {m: scale * np.asarray(yx)[::-1] for m, yx in zip(unique, coords)}


def analyze(root):
    verify_release(root)
    with (
        np.load(root / "Rotterdam_inputs.npz") as inputs,
        np.load(root / "Rotterdam_truth.npz") as truth,
        ZipFile(root / "source/DIC-C2DH-HeLa.zip") as source,
    ):
        metadata = {k: inputs[k] for k in ("movie", "track", "family", "issue", "well")}
        tag = "DIC-C2DH-HeLa/"
        reports = {}
        for annot in ("GT", "ST"):
            alternative = np.full_like(truth["target"], np.nan)
            observed_frames = 0
            for movie in ("01", "02"):
                for block in range(5):
                    frame = 2 * (block * 8 + 7)
                    seg = f"{tag}{movie}_{annot}/SEG/man_seg{frame:03d}.tif"
                    if seg not in source.namelist():
                        continue
                    observed_frames += 1
                    track = f"{tag}{movie}_GT/TRA/man_track{frame:03d}.tif"

                    def image(name):
                        return tifffile.imread(io.BytesIO(source.read(name)))

                    mapped = match_markers(image(track), image(seg), 0.19)
                    for i in np.flatnonzero(
                        (metadata["movie"] == movie) & (metadata["issue"] == block)
                    ):
                        key = int(metadata["track"][i].split("/")[-1])
                        if key in mapped:
                            alternative[i] = mapped[key]
            good = np.isfinite(alternative).all(1) & np.isfinite(truth["target"]).all(1)
            differences = np.linalg.norm(
                alternative[good] - truth["target"][good], axis=1
            )
            output = {
                "available_frames": observed_frames,
                "matched": int(good.sum()),
                "issued": len(good),
                "mean_marker_to_outline_um": (
                    float(differences.mean()) if len(differences) else None
                ),
                "median_marker_to_outline_um": (
                    float(np.median(differences)) if len(differences) else None
                ),
            }
            if good.any():
                for label, exp in (("primary", False), ("all_methods", "both")):
                    ids, names, pred, _ = collect(root, "Rotterdam", False, exp)
                    if not np.array_equal(inputs["ids"], ids):
                        raise ValueError("Cell ID mismatch")
                    meta = {k: v[good] for k, v in metadata.items()}
                    output[label] = {}
                    for endpoint, target in (
                        ("outline", alternative),
                        ("marker", truth["target"]),
                    ):
                        r = assess(
                            names,
                            pred[good],
                            target[good] - inputs["pos"][good, -1],
                            meta,
                            6000,
                        )
                        output[label][endpoint] = {
                            k: r[k]
                            for k in (
                                "rank",
                                "methods",
                                "mae",
                                "best",
                                "gain",
                                "ci95",
                                "scores",
                            )
                        }
            reports[annot] = output
    (root / "annotations.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
