"""Verify earlier Curie receptor images against the published single-cell measurements."""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest, unique_matches


def disk_means(image, xy, radius):
    """Image arrays index y before x. Exclude every incomplete or unknown disk."""
    points = np.asarray(xy, float)
    mean = np.full(len(points), np.nan)
    height, width = image.shape
    valid = np.isfinite(points).all(axis=1)
    coords = np.rint(np.where(np.isfinite(points), points, -1)).astype(int)
    x, y = coords.T
    valid &= (
        (x >= radius) & (x < width - radius) & (y >= radius) & (y < height - radius)
    )
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    use = dx**2 + dy**2 <= radius**2
    mean[valid] = image[y[valid, None] + dy[use], x[valid, None] + dx[use]].mean(axis=1)
    return mean


def controls(points, all_centers, shape):
    moved = np.asarray(points, float).copy()
    moved[:, 0] += np.where(moved[:, 0] + 50 + 5 < shape[1], 50, -50)
    near, _ = cKDTree(all_centers).query(moved)
    moved[near <= 15] = np.nan
    return moved


def earlier_pages(info, count):
    pulses = info["pulses"]
    prior = info["events"]["calibration"]
    if len(pulses) != count or len(set(pulses)) != count:
        raise ValueError("Receptor images and physical pulses disagree")
    if set(prior) - set(pulses) or max(prior) + 10 >= min(info["events"]["held"]) - 6:
        raise ValueError("Unregistered or receiving stimulus")
    return [(i, t) for i, t in enumerate(pulses) if t in prior]


def historical_rows(path, clock, columns, minutes):
    blocks = []
    for frame in pd.read_csv(
        path,
        usecols=[clock, *columns],
        chunksize=50000,
        dtype={k: str for k in columns},
    ):
        earlier = frame.loc[(2 * frame[clock]).isin(minutes)]
        if not earlier.empty:
            blocks.append(earlier.apply(pd.to_numeric, errors="raise"))
    joined = pd.concat(blocks, ignore_index=True)
    return {2 * int(t): grp for t, grp in joined.groupby(clock)}


def rank_agreement(left, right):
    paired = np.isfinite(left) & np.isfinite(right)
    x, y = np.asarray(left)[paired], np.asarray(right)[paired]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def measure(root, source):
    physical = json.loads((root / "source_physical.json").read_text())["Curie"]["files"]
    packaged = json.loads(
        (source / "Curie_packaged_dataset_directory.json").read_text()
    )["entries"]
    pixels, calibrated, sources = [], [], {}
    for folder in sorted((root / "fields").glob("Main*")):
        field = folder.name
        info = json.loads((folder / "source_registry.json").read_text())["field"]
        allowed = set(info["events"]["calibration"])
        trackname = field + "_NucleiIDs.csv"
        tracks = source / ("Curie_" + trackname)
        if digest(tracks) != physical[trackname]["sha256"]:
            raise ValueError("Different nuclear tracking data")
        center = ["Object_Center_0", "Object_Center_1"]
        table = historical_rows(tracks, "frame", ["trackId", *center], allowed)
        tiff = source / ("Curie_" + field.replace("_", "") + "_OptoFGFR.tif")
        receipt = json.loads(
            tiff.with_name(tiff.name + ".range_receipt.json").read_text()
        )
        if (
            digest(tiff) != receipt["sha256"]
            or tiff.stat().st_size != receipt["publisher_bytes"]
        ):
            raise ValueError("Receptor stack differs from received source")
        sources[tiff.name] = receipt
        object_coords = ["Center of the object_0", "Center of the object_1"]
        reference = {}
        if info["acquisition"] == "Main15Rep":
            path = source / ("Curie_" + field + "_OptoFGFRintensities.csv")
            native = next(
                x
                for x in packaged
                if x["name"]
                == "Datasets/"
                + field.replace("_", "/")
                + "/"
                + field.split("_")[1]
                + "_OptoFGFRintensities.csv"
            )
            if (
                path.stat().st_size != native["bytes"]
                or zlib.crc32(path.read_bytes()) != native["crc"]
            ):
                raise ValueError("Packaged receptor reference differs")
            reference = historical_rows(
                path, "timestep", [*object_coords, "Mean Intensity"], allowed
            )
            sources[path.name] = {
                "sha256": digest(path),
                "publisher_crc32": native["crc"],
            }
        with tifffile.TiffFile(tiff) as movie:
            for idx, t in earlier_pages(info, len(movie.pages)):
                raw = movie.pages[idx].asarray()
                if raw.shape != (512, 512) or raw.dtype != np.uint16:
                    raise ValueError("Unexpected original receptor plane")
                tr = table[t].dropna(subset=center)
                tr = tr[tr.trackId > 0]
                all_centers = tr[center].to_numpy()
                unique = ~(
                    tr.trackId.duplicated(keep=False)
                    | tr.duplicated(center, keep=False)
                )
                tr = tr.loc[unique]
                xy = tr[center].to_numpy()
                five = disk_means(raw, xy, 5)
                two = disk_means(raw, xy, 2)
                displaced = disk_means(raw, controls(xy, all_centers, raw.shape), 5)
                cell = pd.DataFrame(
                    {
                        "field": field,
                        "minute": t,
                        "track": tr.trackId.to_numpy(),
                        "disk5": five,
                        "disk2": two,
                        "displaced": displaced,
                    }
                )
                record = {
                    "field": field,
                    "acquisition": info["acquisition"],
                    "minute": t,
                    "dose": info["levels"][idx],
                    "tracks": len(tr),
                    "complete_disks": int(np.isfinite(five).sum()),
                    "control_disks": int(np.isfinite(displaced).sum()),
                    "saturated": int((raw == 65535).sum()),
                }
                for percentile in (5, 50, 95, 99):
                    record["pixel_p" + str(percentile)] = float(
                        np.percentile(raw, percentile)
                    )
                record["disk5_median"] = float(np.nanmedian(five))
                record["disk2_median"] = float(np.nanmedian(two))
                record["control_median"] = (
                    float(np.nanmedian(displaced))
                    if np.isfinite(displaced).any()
                    else np.nan
                )
                if reference:
                    ref = reference[t].dropna(subset=object_coords)
                    ti, oi = unique_matches(xy, ref[object_coords].to_numpy())
                    published = ref["Mean Intensity"].to_numpy()[oi]
                    record["original_pairs"] = len(ti)
                    record["original_spearman"] = rank_agreement(published, five[ti])
                    record["transposed_spearman"] = rank_agreement(
                        published, disk_means(raw, xy[:, ::-1], 5)[ti]
                    )
                    record["published_median"] = (
                        float(np.median(published)) if len(ti) else np.nan
                    )
                calibrated.append(cell)
                pixels.append(record)
    events = pd.DataFrame(pixels)
    out = root / "repro/receptor_earlier_events.csv"
    events.to_csv(out, index=False)
    cells = pd.concat(calibrated, ignore_index=True)
    cell_path = root / "repro/receptor_earlier_cells.csv.gz"
    cells.to_csv(cell_path, index=False, compression={"method": "gzip", "mtime": 0})
    main = events[events.acquisition == "Main15Rep"]
    validation = main.groupby("field")[
        ["original_spearman", "transposed_spearman"]
    ].median()
    usable = (
        len(validation) == 2
        and validation.original_spearman.ge(0.70).all()
        and (validation.original_spearman > validation.transposed_spearman).all()
    )
    stats = [
        "pixel_p5",
        "pixel_p50",
        "pixel_p95",
        "pixel_p99",
        "saturated",
        "disk5_median",
        "disk2_median",
        "control_median",
    ]
    report = {
        "design": digest(root / "repro/receptor_measurement_check.md"),
        "sources": sources,
        "field_validation": json.loads(validation.to_json(orient="index")),
        "cell_measurement_valid": bool(usable),
        "historical_cells": len(cells),
        "field_events": len(events),
        "events_sha256": digest(out),
        "cell_measurements_sha256": digest(cell_path),
        "fields": json.loads(
            events.groupby("field")[stats].median().to_json(orient="index")
        ),
        "by_dose": json.loads(
            events.groupby(["field", "dose"])[stats]
            .median()
            .reset_index()
            .to_json(orient="records")
        ),
    }
    if usable:
        paired = []
        for field, fr in cells.groupby("field"):
            obs = pd.read_csv(root / "fields" / field / "early.csv.gz").pivot(
                index="track", columns="minute", values="nucleus"
            )
            for t, group in fr.groupby("minute"):
                signal = obs.reindex(
                    index=group.track, columns=[t - 6, t - 4, t - 2, t + 10]
                ).to_numpy()
                valid = (np.isfinite(signal) & (signal > 0)).all(axis=1)
                response = np.full(len(signal), np.nan)
                response[valid] = np.log2(
                    np.median(signal[valid, :3], axis=1) / signal[valid, -1]
                )
                paired.append(
                    {
                        "field": field,
                        "minute": t,
                        "paired": int((valid & np.isfinite(group.disk5)).sum()),
                        "spearman": rank_agreement(group.disk5, response),
                    }
                )
        cov = pd.DataFrame(paired).merge(
            events[["field", "minute", "dose"]],
            on=["field", "minute"],
            validate="one_to_one",
        )
        cp = root / "repro/receptor_historical_response.csv"
        cov.to_csv(cp, index=False)
        report["paired_earlier_response"] = {
            "sha256": digest(cp),
            "by_field": json.loads(
                cov.groupby("field")
                .agg(
                    paired=("paired", "sum"),
                    within_pulse_median_rho=("spearman", "median"),
                )
                .to_json(orient="index")
            ),
        }
    immutable(root / "repro/receptor_earlier_report.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    measure(args.root, args.source)
