"""Reconstruct tracked positions independently from the original CSV and annotated images."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import center_of_mass
import tifffile


def reading_points(path, hidden):
    positions = {}
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["cell_line"] != "HeLa":
                continue
            seconds = float(record["time"])
            slot = int(np.floor(seconds / 1200 + 0.5))
            if not 0 <= slot < 40 or (slot % 8 == 7) != hidden:
                continue
            if abs(slot * 1200 - seconds) > 120:
                raise ValueError("Unexpected frame time in Reading")
            track = "/".join(record[k] for k in ("repeat", "well", "video", "TID"))
            key = track, slot
            if key in positions:
                raise ValueError("Duplicate track coordinate")
            positions[key] = (float(record["x"]), float(record["y"]))
    return positions


def rotterdam_points(path, hidden):
    positions = {}
    with ZipFile(path) as archive:
        for movie in ("01", "02"):
            for slot in range(40):
                if (slot % 8 == 7) != hidden:
                    continue
                name = f"DIC-C2DH-HeLa/{movie}_GT/TRA/man_track{2*slot:03d}.tif"
                plane = tifffile.imread(io.BytesIO(archive.read(name)))
                labels = np.unique(plane)
                labels = labels[labels > 0]
                centers = center_of_mass(np.ones(plane.shape, np.uint8), plane, labels)
                for label, (row, column) in zip(labels, centers):
                    positions[(f"{movie}/{label}", slot)] = (0.19 * column, 0.19 * row)
    return positions


def rebuild(points, tracks, blocks, offsets):
    return np.array(
        [
            [
                points.get((track, 8 * block + offset), (np.nan, np.nan))
                for offset in offsets
            ]
            for track, block in zip(tracks, blocks)
        ]
    )


def validate_coordinates(source, saved):
    if source.shape != saved.shape or not np.array_equal(
        np.isnan(source), np.isnan(saved)
    ):
        raise ValueError("Different availability of original physical positions")
    err = np.nanmax(abs(source - saved))
    if err > 1e-8:
        raise ValueError("Original coordinates disagree with benchmark")
    return float(err)


def review(root, site, full):
    name, reader = (
        ("reading_tracks.csv", reading_points)
        if site == "Reading"
        else ("DIC-C2DH-HeLa.zip", rotterdam_points)
    )
    path = root / "source" / name
    with path.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    inputs = json.loads((root / f"{site}_inputs.json").read_text())
    if source_sha != inputs["source_sha256"]:
        raise ValueError("Changed original acquisition")
    with np.load(root / f"{site}_inputs.npz") as bank:
        tracks, blocks, movies = (bank[k] for k in ("track", "issue", "movie"))
        observed = rebuild(reader(path, False), tracks, blocks, range(7))
        receipt = dict(
            site=site,
            source_sha256=source_sha,
            observed_positions=len(tracks) * 7,
            max_coordinate_error=validate_coordinates(observed, bank["pos"]),
        )
        if not full:
            return receipt
        from repeat_motion_score import verify_release

        verify_release(root)
        target = rebuild(reader(path, True), tracks, blocks, [7])[:, 0]
        with np.load(root / f"{site}_truth.npz") as labels:
            receipt.update(
                target_positions=int(np.isfinite(target[:, 0]).sum()),
                max_target_error=validate_coordinates(target, labels["target"]),
            )
        scores = json.loads((root / "scores.json").read_text())[site]
        from repeat_motion import NOMINEE

        for partition, folder in (
            ("primary", "banks"),
            ("disjoint", "separate_families"),
            ("with_chronos2", "banks"),
            ("with_both_time_models", "banks"),
        ):
            table = {}
            rows = {k: i for i, k in enumerate(bank["ids"])}
            ids = []
            for block in np.unique(blocks):
                subset = {}
                local_ids = None
                files = list((root / folder).glob(f"{site}_*_{block}.npz"))
                if partition.startswith("with_"):
                    files.append(root / "sequence" / f"{site}_chronos2_{block}.npz")
                if partition == "with_both_time_models":
                    files.append(root / "sequence" / f"{site}_chronos3_{block}.npz")
                for packed in sorted(files):
                    with np.load(packed) as predictions:
                        order = predictions["ids"].tolist()
                        if local_ids is not None and order != local_ids:
                            raise ValueError(
                                "Challengers used different physical cells"
                            )
                        local_ids = order
                        for key, values in zip(
                            predictions["names"],
                            predictions["values"].transpose(1, 0, 2),
                        ):
                            subset[str(key)] = values
                if local_ids is None:
                    raise ValueError(
                        f"No source-linked forecast bank for block {block}"
                    )
                aligned = subset["aligned/tabicl/median"]
                subset[NOMINEE] = 0.5 * aligned + 0.5 * subset["robust_ar"]
                subset["blend/aligned_trees_tabicl"] = 0.5 * (
                    aligned + subset["aligned/extra"]
                )
                subset["blend/ou_tabicl"] = 0.5 * (
                    aligned + subset["ou/observation_noise"]
                )
                if partition != "disjoint":
                    subset["blend/public"] = (
                        aligned
                        + subset["aligned/tabdpt/median"]
                        + subset["aligned/kumo_large/median"]
                    ) / 3
                for key, value in subset.items():
                    table.setdefault(key, []).append(value)
                ids.extend(rows[i] for i in local_ids)
            ids = np.asarray(ids)
            errors = {}
            for key, chunks in table.items():
                absolute = observed[ids, -1] + np.concatenate(chunks)
                distance = np.hypot(*(absolute - target[ids]).T)
                errors[key] = np.mean(
                    [
                        np.nanmean(distance[movies[ids] == m])
                        for m in np.unique(movies[ids][np.isfinite(distance)])
                    ]
                )
            expected = scores[partition]["scores"]
            if set(expected) != set(errors):
                raise ValueError("Different competitor list in independent replay")
            diff = max(abs(v - expected[k]["mae"]) for k, v in errors.items())
            if diff > 1e-8:
                raise ValueError("Movie-weighted errors disagree")
            receipt[partition] = dict(
                methods=len(errors),
                max_error_difference=diff,
                best=min(errors, key=errors.get),
            )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("observed", "full"))
    args = parser.parse_args()
    reports = [
        review(args.root, site, args.stage == "full")
        for site in ("Reading", "Rotterdam")
    ]
    (args.root / f"source_review_{args.stage}.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )
